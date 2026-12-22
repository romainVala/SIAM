import os.path
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import glob, inspect, json, queue, re, threading, time

import shutil
import torch, numpy as np
import pandas as pd
import torchio as tio
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json, load_pickle, \
    load_json

sys.stdout = open(os.devnull, 'w')
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
import nnunetv2.inference.predict_from_raw_data as _nnunet_pfrd
from nnunetv2.inference.export_prediction import export_prediction_from_logits as _nnunet_export_prediction_from_logits, \
    convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.inference.data_iterators import preprocess_fromfiles_save_to_queue, preprocess_fromnpy_save_to_queue
try:  # nnU-Net >= 2.9
    from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming, nearest_source_index
except ImportError:
    nnUNetPredictorStreaming = None
from nnunetv2.imageio.base_reader_writer import BaseReaderWriter
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from nnunetv2.configuration import ANISO_THRESHOLD
from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis, resample_data_or_seg_to_shape
from nnunetv2.preprocessing.resampling.resample_torch import resample_torch_fornnunet
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from scipy import ndimage as ndi
sys.stdout = sys.__stdout__

from SIAMpred.slicer_scene import all_lab_table, all_lab_prefix, check_one_gm, ALL_LAB_TABLE, region_of_dir
from SIAMpred.paths import region_dir_name, get_model_path_and_fold, addprefixtofilenames, get_parent_path, gfile, gdir


# nnU-Net that reads .safetensors checkpoints (the v0.4 weights, model 4). 2.9 is not on PyPI yet : same pinned
# commit of the nnU-Net master as in pyproject.toml and the Dockerfile
NNUNET_SAFETENSORS_INSTALL = \
    'pip install "nnunetv2 @ https://github.com/MIC-DKFZ/nnUNet/archive/9920db74331c3a8a6813357c9ba4fde5e5104998.tar.gz"'

SEG_EXT = '.nii.gz'  # extension of everything written by nnUNet / intermediate files
# nnUNet readers sharing the same axis convention: array (c, z, y, x), spacing (z, y, x)
COMPATIBLE_READERS = ('SimpleITKIO', 'NibabelIO', 'NibabelIOWithReorient')


@contextmanager
def _filter_stdout(drop_substrings):
    """Suppress stdout lines containing any of the given substrings."""
    real = sys.stdout

    class _Filter:
        def __init__(self):
            self._buf = ''

        def write(self, s):
            self._buf += s
            while '\n' in self._buf:
                line, self._buf = self._buf.split('\n', 1)
                if not any(sub in line for sub in drop_substrings):
                    real.write(line + '\n')

        def flush(self):
            if self._buf and not any(sub in self._buf for sub in drop_substrings):
                real.write(self._buf)
            self._buf = ''
            real.flush()

    sys.stdout = _Filter()
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stdout = real


# ============================================================================
# Canonical orientation on the fly (no toCano_ file)
# ============================================================================
def _find_nifti(f):
    """Accept file names with or without extension."""
    if f.endswith(('.nii.gz', '.nii')):
        return f
    for ext in ('.nii.gz', '.nii'):
        if os.path.isfile(f + ext):
            return f + ext
    raise FileNotFoundError(f)


def _tio_to_nnunet(images):
    """
    List of torchio images (one per input channel, same grid, original orientation)
    -> nnUNet array (c, z, y, x) in canonical (RAS) orientation + siam_stuff (needed to go back).
    Shared by the file reader and the in-memory region inputs : both see exactly the same data.
    """
    arrays, st = [], None
    for ti in images:
        tc = tio.ToCanonical()(ti)
        if tc.num_channels != 1:
            raise ValueError(f'3D image expected : {ti.path} has {tc.num_channels} channels')
        if st is None:
            st = dict(orientation=tuple(ti.orientation),
                      original_shape=tuple(ti.spatial_shape),
                      original_affine=np.array(ti.affine),
                      canonical_shape=tuple(tc.spatial_shape),
                      canonical_affine=np.array(tc.affine),
                      native_spacing=[float(s) for s in tc.spacing[::-1]])  # (x, y, z) -> (z, y, x)
        else:
            if tuple(tc.spatial_shape) != st['canonical_shape']:
                raise ValueError(f'shape mismatch between input channels : {ti.path}')
            if not np.allclose(tc.affine, st['canonical_affine'], atol=1e-3):
                print(f'WARNING affine mismatch between input channels : {ti.path}')
        data = tc.numpy()[0].astype(np.float32)          # (x, y, z)
        arrays.append(data.transpose((2, 1, 0))[None])  # -> (1, z, y, x) as SimpleITKIO
    return np.vstack(arrays), st


def _canonical_to_original(image, st):
    """
    Bring an image defined in canonical (RAS) space back to the original grid.
    Same grid up to axis permutation / flip -> nearest neighbour resampling is exact.
    The reference grid is rebuilt from (shape, affine) : works for in-memory crops too.
    """
    if st['orientation'] == ('R', 'A', 'S'):
        return image  # ToCanonical did nothing, canonical grid == original grid
    reference = tio.LabelMap(tensor=torch.zeros((1, *st['original_shape']), dtype=torch.uint8),
                             affine=st['original_affine'])
    return tio.Resample(target=reference)(image)


AUTO_ZOOM_RANGE = (0.7, 1.3)     # zoom -1 : scaling range used for the training of the models
AUTO_ZOOM_ISOTROPY_TOL = 0.05    # zoom -1 : max relative difference between the voxel dimensions


def _auto_zoom(native_spacing, target_spacing, name=''):
    """
    zoom -1 : zoom = model spacing / real voxel size, so that the final tissue model sees the image at exactly
    its own spacing (no resampling). Returns the per axis spacing to use.
    ValueError if the voxel is not isotropic or if the zoom is outside AUTO_ZOOM_RANGE.
    """
    native = np.asarray(native_spacing, dtype=float)
    target = float(np.mean(target_spacing))
    vox = float(native.mean())
    native_str = 'x'.join(f'{v:g}' for v in native)
    lo, hi = AUTO_ZOOM_RANGE
    if native.max() - native.min() > AUTO_ZOOM_ISOTROPY_TOL * vox:
        raise ValueError(f'--zoom -1 {name}: voxel size {native_str} mm is not isotropic (more than '
                         f'{100 * AUTO_ZOOM_ISOTROPY_TOL:g} % difference between the dimensions). Reslice the volume '
                         f'to an isotropic voxel size, or use --zoom 0 (header) or --zoom x.x')
    zoom = target / vox
    if not lo <= zoom <= hi:
        raise ValueError(f'--zoom -1 {name}: voxel size {native_str} mm would need a zoom {zoom:.3f} outside the '
                         f'training range [{lo} {hi}] (final tissue model at {target:g} mm : voxel size must be in '
                         f'[{target / hi:.3g} {target / lo:.3g}] mm). Reslice the volume, or use --zoom 0 (header) '
                         f'or --zoom x.x')
    print(f'zoom -1 {name}: voxel size {native_str} mm -> zoom {zoom:.3f} (model spacing {target:g} mm)')
    return [float(t) for t in target_spacing]


def _input_spacing(native_spacing, spacing_zoom=None, auto_zoom_spacing=None):
    """
    Spacing given to nnUNet (the image is not resliced, only its declared spacing changes) :
    zoom -1 (auto_zoom_spacing set) : see _auto_zoom ; zoom > 0 : header spacing * zoom (per axis) ; else header spacing
    """
    if auto_zoom_spacing is not None:
        return _auto_zoom(native_spacing, auto_zoom_spacing)
    zoom = 1.0 if spacing_zoom is None else float(spacing_zoom)
    return [float(s) * zoom for s in native_spacing]


class CanonicalNiftiIO(BaseReaderWriter):
    """
    In-memory equivalent of the former toCano_ file:
      read  : reorientation to RAS (tio.ToCanonical) ; spacing optionally zoomed (spacing_zoom, auto_zoom_spacing)
      write : optional tissue mask (sub-regions), then back to the original grid with the true affine
    auto_zoom_spacing is given in nnUNet array order (z, y, x), before transpose_forward.
    """
    supported_file_endings = ['.nii.gz', '.nii']

    def __init__(self, spacing_zoom=None, auto_zoom_spacing=None):
        super().__init__()
        self.spacing_zoom = spacing_zoom
        self.auto_zoom_spacing = auto_zoom_spacing

    def read_images(self, image_fnames):
        data, st = _tio_to_nnunet([tio.ScalarImage(_find_nifti(f)) for f in image_fnames])
        spacing = _input_spacing(st['native_spacing'], self.spacing_zoom, self.auto_zoom_spacing)
        return data, {'spacing': spacing, 'siam_stuff': st}

    def read_seg(self, seg_fname):
        return self.read_images((seg_fname,))

    def write_seg(self, seg, output_fname, properties):
        st = properties['siam_stuff']
        mask = st.get('tissue_mask')  # (z, y, x) bool, sub-regions only
        if mask is not None:
            if mask.shape != seg.shape:
                raise ValueError(f'tissue mask shape {mask.shape} != prediction shape {seg.shape} for {output_fname}')
            # check there is no background left inside the mask (should never happen)
            nb_bg_in_mask = int(((seg == 0) & mask).sum())
            if nb_bg_in_mask > 0:
                raise ValueError(
                    f'{nb_bg_in_mask} background voxels ({100 * nb_bg_in_mask / int(mask.sum()):.2f} % of the mask) '
                    f'predicted inside the tissue mask for {output_fname} : force_no_background not applied ?')
            seg = seg * mask
        seg = seg.transpose((2, 1, 0))  # (z, y, x) -> (x, y, z)
        seg = seg.astype(np.uint8 if seg.max() < 256 else np.int16)
        il = tio.LabelMap(tensor=torch.from_numpy(np.ascontiguousarray(seg))[None],
                          affine=st['canonical_affine'])
        _canonical_to_original(il, st).save(output_fname)


class PlansManagerCanonical(PlansManager):
    """Plans manager returning CanonicalNiftiIO (must stay at module level : pickled for nnUNet workers)."""
    @property
    def image_reader_writer_class(self):
        return partial(CanonicalNiftiIO, spacing_zoom=self.plans.get('siam_spacing_zoom'),
                       auto_zoom_spacing=self.plans.get('siam_auto_zoom_spacing'))


def torch_seg_resampling_settles_ties():
    """True if resample_torch_fornnunet settles the ties between labels as the default resampling does (seg_tiebreak
    argument, nnU-Net >= 2.9). Before, the two resamplings do not give the same labels, even for a factor 2."""
    return 'seg_tiebreak' in inspect.signature(resample_torch_fornnunet).parameters


def _torch_seg_kwargs(default_fn):
    """
    Arguments of resample_torch_fornnunet equivalent to the seg resampling of the plans, or None if there is no
    equivalent : another function than nnU-Net's default one, or an order other than 1 (the torch path is linear).
    """
    if getattr(getattr(default_fn, 'func', None), '__name__', None) != 'resample_data_or_seg_to_shape':
        return None
    kw = default_fn.keywords
    if not kw.get('is_seg') or kw.get('order') != 1:
        return None
    torch_kw = {'force_separate_z': kw.get('force_separate_z', False)}  # default of resample_data_or_seg_to_shape
    torch_kw.update({k: kw[k] for k in ('separate_z_anisotropy_threshold', 'seg_tiebreak') if k in kw})
    return torch_kw


def _resample_labels(data, new_shape, *args, default_fn, torch_kwargs, **kwargs):
    """
    Labels of the previous stage (cascade), with the torch implementation of nnU-Net : about 10 times faster than the
    default one (skimage, one thread, one call per label). Same labels for a 1 mm input (resampled by exactly 2 : the
    interpolation weights are exact in floating point). For any other factor, the labels can only differ where two of
    them have nearly the same score (less than 0.0005 apart, the torch scores are float16 : 5 voxels per million for a
    0.7 mm input). Plans without a torch equivalent (torch_kwargs None) : default function.
    """
    if torch_kwargs is not None:
        return resample_torch_fornnunet(data, new_shape, *args, is_seg=True, **{**torch_kwargs, **kwargs})
    return default_fn(data, new_shape, *args, **kwargs)


def _cubic_matrix(n_in, n_out):
    """(n_out, n_in) matrix of the 1D cubic resampling of the default function (skimage resize = scipy zoom with these
    options), obtained by resampling the unit vectors"""
    return torch.from_numpy(np.stack([ndi.zoom(e, n_out / n_in, order=3, mode='nearest', grid_mode=True)
                                      for e in np.eye(n_in)], axis=1))


def _resample_image(data, new_shape, current_spacing, new_spacing, *args, default_fn, **kwargs):
    """
    Cubic resampling of the input image. The cubic spline is separable : one matrix product per axis (float64) gives the
    values of the default function (skimage, one thread, 64 neighbours per voxel) up to the float32 rounding, about 10
    times faster. One thread too : the products are too small to share, more threads are slower, and much slower when
    several preprocessing workers run together. Anisotropic inputs (separate z) and any other setting : default function.
    """
    fn, options = default_fn.func, default_fn.keywords
    new_shape = [int(n) for n in new_shape]
    if (fn is not resample_data_or_seg_to_shape or options.get('is_seg') or options.get('order') != 3 or args or kwargs
            or not isinstance(data, np.ndarray) or data.dtype != np.float32 or list(data.shape[1:]) == new_shape
            or determine_do_sep_z_and_axis(options.get('force_separate_z'), current_spacing, new_spacing,
                                           options.get('separate_z_anisotropy_threshold', ANISO_THRESHOLD))[0]):
        return default_fn(data, new_shape, current_spacing, new_spacing, *args, **kwargs)
    mx, my, mz = [_cubic_matrix(i, o) for i, o in zip(data.shape[1:], new_shape)]
    out = np.empty((len(data), *new_shape), dtype=np.float32)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for image, image_out in zip(data, out):
            x = torch.from_numpy(image).double()
            x = (mx @ x.flatten(1)).unflatten(1, x.shape[1:])
            for i in range(len(x)):  # slice by slice, to limit the memory
                image_out[i] = (my @ x[i] @ mz.T).numpy()
            np.clip(image_out, image.min(), image.max(), out=image_out)  # as skimage
    finally:
        torch.set_num_threads(threads)
    return out


def _bounding_box(mask, margin=(0, 0, 0)):
    """slices of the bounding box of a 3D mask, enlarged by margin (voxels per axis)"""
    box = []
    for axis, m in enumerate(margin):
        index = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        box.append(slice(max(int(index[0]) - m, 0), min(int(index[-1]) + 1 + m, mask.shape[axis])))
    return tuple(box)


class _NormalizedPreprocessor(DefaultPreprocessor):
    """default preprocessing of an image that is already normalized"""
    def _normalize(self, data, *args):
        return data


class PreprocessorSIAM(DefaultPreprocessor):
    """
    fast mode, second stage of the cascade : once normalized as a whole, the image is cropped to the head found by the
    first stage, so that the tiles cover the head and not the whole field of view. Other cases : default preprocessing.
    """
    HEAD_MARGIN = 10  # mm

    def run_case_npy(self, data, seg, properties, plans_manager, configuration_manager, dataset_json, return_seg=True):
        # return_seg by name : nnU-Net looks for it in the signature
        args = plans_manager, configuration_manager, dataset_json, return_seg
        if (seg is None or not plans_manager.plans.get('siam_fast') or not (seg > 0).any() or not data.any()
                or self._normalization_needs_nonzero_mask(configuration_manager)):
            return super().run_case_npy(data, seg, properties, *args)
        shape = data.shape[1:]
        assert shape == seg.shape[1:], f'image {shape} and output of the previous stage {seg.shape[1:]} : other grid'
        nonzero = _bounding_box((data != 0).any(axis=0))  # as nnU-Net : normalized on this part of the image
        data = self._normalize(data[(slice(None), *nonzero)].astype(np.float32), None, configuration_manager,
                               plans_manager.foreground_intensity_properties_per_channel)
        seg = seg[(slice(None), *nonzero)]
        head = _bounding_box(seg[0] > 0, [int(np.ceil(self.HEAD_MARGIN / s)) for s in properties['spacing']])
        data, seg, properties = _NormalizedPreprocessor(verbose=self.verbose).run_case_npy(
            data[(slice(None), *head)], seg[(slice(None), *head)], properties, *args)
        # position in the whole image, in the axis order of the model
        order = plans_manager.transpose_forward
        start = [nonzero[i].start + head[i].start for i in order]
        properties['shape_before_cropping'] = tuple(shape[i] for i in order)
        properties['bbox_used_for_cropping'] = [[lo + o, hi + o] for (lo, hi), o in
                                                zip(properties['bbox_used_for_cropping'], start)]
        return data, seg, properties


class ConfigurationManagerSIAM(ConfigurationManager):
    """Configuration manager using _resample_labels, _resample_image and PreprocessorSIAM (must stay at module level :
    pickled for nnUNet workers)."""
    @property
    def preprocessor_class(self):
        default_class = super().preprocessor_class
        return PreprocessorSIAM if default_class is DefaultPreprocessor else default_class

    @property
    def resampling_fn_data(self):
        return partial(_resample_image, default_fn=super().resampling_fn_data)

    @property
    def resampling_fn_seg(self):
        default_fn = super().resampling_fn_seg
        return partial(_resample_labels, default_fn=default_fn, torch_kwargs=_torch_seg_kwargs(default_fn))


# ============================================================================
# High resolution output (segmentation at the model resolution, no resampling to the input grid)
# ============================================================================
def _highres_prefix(spacing):
    """0.5 -> 'r05_' , 0.75 -> 'r075_'"""
    return 'r' + f'{min(spacing):g}'.replace('.', '') + '_'


def _highres_name(file_truncated, prefix):
    return os.path.join(os.path.dirname(file_truncated), prefix + os.path.basename(file_truncated))


def _label_mask(data, labels):
    mask = torch.zeros_like(data, dtype=torch.bool)
    for lab in labels:
        mask |= data == lab
    return mask


def _highres_labels(predicted_logits, label_manager):
    """Segmentation at the model resolution (numpy, axis order of the model) from the logits"""
    logits = torch.from_numpy(predicted_logits) if isinstance(predicted_logits, np.ndarray) else predicted_logits
    if logits.ndim != 4:
        raise ValueError('save_highres is only supported for 3d configurations')
    with torch.no_grad():
        if label_manager.has_regions:
            seg = label_manager.convert_logits_to_segmentation(logits.float())
            seg = seg.cpu().numpy() if torch.is_tensor(seg) else np.asarray(seg)
        else:  # argmax slice by slice : no float32 copy of the whole 4D logits (many classes)
            seg = torch.empty(logits.shape[1:], dtype=torch.int16)
            for z in range(logits.shape[1]):
                seg[z] = logits[:, z].float().argmax(0)
            seg = seg.numpy()
    return seg


def _export_highres(predicted_logits, properties, plans_manager, dataset_json, output_file_truncated, prefix):
    """Segmentation at the model resolution from the logits, see _save_highres"""
    if isinstance(dataset_json, str):
        dataset_json = load_json(dataset_json)
    seg = _highres_labels(predicted_logits, plans_manager.get_label_manager(dataset_json))
    _save_highres(seg, properties, plans_manager, output_file_truncated, prefix)


def _save_highres(seg, properties, plans_manager, output_file_truncated, prefix):
    """
    Segmentation at the model resolution, uncropped into a full high res grid.
    Saved in canonical (RAS) orientation, with the affine matching the nnUNet resampling
    (edge aligned, effective voxel size = cropped extent / resampled shape).
    Sub-regions : restricted to the region label of the high res tissue prediction.
    """
    st = properties['siam_stuff']
    output_file = _highres_name(output_file_truncated, prefix) + SEG_EXT
    hm = st.get('highres_mask')
    if hm is not None and not os.path.isfile(hm['file']):
        print(f'WARNING no high res tissue prediction {hm["file"]} : high res output {output_file} skipped')
        return

    # all shapes / bbox below are in nnUNet transposed order (transpose_forward)
    n_crop = np.array(properties['shape_after_cropping_and_before_resampling'], dtype=float)
    full = np.array(properties['shape_before_cropping'], dtype=float)
    bbox_start = np.array([b[0] for b in properties['bbox_used_for_cropping']], dtype=float)
    m = np.array(seg.shape)
    r = n_crop / m                                          # input voxels per high res voxel
    start_hr = np.round(bbox_start / r).astype(int)
    full_hr = np.maximum(np.ceil(full / r).astype(int), start_hr + m)
    t = 0.5 * r - 0.5 + bbox_start - start_hr * r           # input (continuous) index of high res voxel 0

    seg_full = np.zeros(full_hr, dtype=np.uint8 if seg.max() < 256 else np.int16)
    seg_full[tuple(slice(s, s + k) for s, k in zip(start_hr, m))] = seg

    # back to the reader array order (z, y, x), then torchio order (x, y, z)
    tb = list(plans_manager.transpose_backward)
    seg_full, r, t = seg_full.transpose(tb), r[tb], t[tb]
    seg_xyz = np.ascontiguousarray(seg_full.transpose((2, 1, 0)))
    M = np.eye(4)
    M[:3, :3] = np.diag(r[::-1])
    M[:3, 3] = t[::-1]
    il = tio.LabelMap(tensor=torch.from_numpy(seg_xyz)[None], affine=st['canonical_affine'] @ M)

    if hm is not None:
        itis = tio.LabelMap(hm['file'])
        imask = tio.LabelMap(tensor=_label_mask(itis.data, hm['labels']).to(torch.uint8), affine=itis.affine)
        mask = tio.Resample(target=il)(imask).data > 0  # nearest neighbour, grids almost aligned
        nb_out = int((mask & (il.data == 0)).sum())
        if nb_out > 0:
            print(f'WARNING {nb_out} high res tissue voxels outside the region crop for {output_file}')
        il.set_data(il.data * mask.to(il.data.dtype))

    il.save(output_file)
    print(f'saving high res {output_file}')


def _export_prediction_from_logits_siam(predicted_array_or_file, properties_dict, configuration_manager,
                                        plans_manager, dataset_json_dict_or_file, output_file_truncated,
                                        save_probabilities=False, *args, **kwargs):
    """nnUNet export + optional high res export (module level : pickled for the export workers)."""
    prefix = plans_manager.plans.get('siam_highres_prefix')
    if prefix is not None and 'siam_stuff' in properties_dict:
        _export_highres(predicted_array_or_file, properties_dict, plans_manager,
                        dataset_json_dict_or_file, output_file_truncated, prefix)
    return _nnunet_export_prediction_from_logits(predicted_array_or_file, properties_dict, configuration_manager,
                                                 plans_manager, dataset_json_dict_or_file, output_file_truncated,
                                                 save_probabilities, *args, **kwargs)


# predict_from_data_iterator looks up this global at call time : inject our export
# (the original is imported from export_prediction, so a module reload cannot wrap twice)
_nnunet_pfrd.export_prediction_from_logits = _export_prediction_from_logits_siam


# ============================================================================
# Streaming inference (nnU-Net >= 2.9)
# ============================================================================
class _InputGridSegmentation:
    """
    Segmentation on the input grid, from the logits at the model resolution given plane by plane by the streaming
    prediction (which calls begin and put, as for its writer of the probabilities). Same resampling as the streaming
    prediction itself : with --HR one pass of the network gives both resolutions.
    """
    def __init__(self, predictor, properties, source_shape):
        self.predictor, self.properties = predictor, properties
        self.source, self.target = list(source_shape), list(properties['shape_after_cropping_and_before_resampling'])

    def begin(self, slab_axis):
        p, a = self.predictor, slab_axis
        self.perm = [a] + [i for i in range(3) if i != a]
        source, self.shape = [self.source[i] for i in self.perm], [self.target[i] for i in self.perm]
        separate_z = p.separate_z_for_case(self.properties)  # (low resolution axis, rule) or None
        self.select = None
        if separate_z is not None and separate_z[0] != a:
            k = self.perm.index(separate_z[0])
            self.select = k, nearest_source_index(source[k], self.shape[k], separate_z[1]).to(p.device)
        rule = separate_z[1] if separate_z is not None and separate_z[0] == a else None
        maps = p._slab_coordinate_map(source[0], self.shape[0], p.device, rule)
        self.lower, self.upper, self.weight = [m.tolist() for m in maps]
        self.seg = torch.zeros(self.shape, dtype=p._seg_dtype(), device=p.device)
        self.planes, self.done = {}, 0

    def put(self, j, logits):
        if self.select is not None:
            logits = logits.index_select(*self.select)
        self.planes[j] = torch.nn.functional.interpolate(logits[None], size=self.shape[1:], mode='bilinear',
                                                         align_corners=False)[0]
        while self.done < self.shape[0] and max(self.lower[self.done], self.upper[self.done]) <= j:
            i0, i1, w = self.lower[self.done], self.upper[self.done], self.weight[self.done]
            plane = self.planes[i0] if i0 == i1 else (1.0 - w) * self.planes[i0] + w * self.planes[i1]
            self.seg[self.done] = self.predictor._reduce_to_seg(plane, self.seg.dtype)
            self.done += 1
        needed = min(self.lower[self.done], self.upper[self.done]) if self.done < self.shape[0] else j + 1
        self.planes = {i: plane for i, plane in self.planes.items() if i >= needed}

    def result(self):
        seg = self.seg.permute([self.perm.index(i) for i in range(3)]).cpu().numpy()
        return self.predictor._revert_geometry(seg, self.properties)


def _export_segmentation_siam(segmentation, properties, output_file_truncated, plans_manager, file_ending):
    """Writes the output of nnUNetPredictorSIAM._predict_case (module level : pickled for the export workers)."""
    segmentation, seg_highres = segmentation
    if seg_highres is not None:
        _save_highres(seg_highres, properties, plans_manager, output_file_truncated,
                      plans_manager.plans['siam_highres_prefix'])
    plans_manager.image_reader_writer_class().write_seg(segmentation, output_file_truncated + file_ending, properties)


# ============================================================================
# Predictor
# ============================================================================
def _model_spacing_before_transpose(plans_manager, configuration_manager):
    """Target spacing of the model, expressed in the reader array order (before transpose_forward)."""
    spacing = configuration_manager.spacing
    if len(spacing) != 3:
        raise ValueError('model spacing options (zoom -1, save_highres) only supported for 3d configurations')
    return [float(spacing[i]) for i in plans_manager.transpose_backward]


def _checkpoint_configuration(model_folder):
    """nnUNet configuration the model was trained with (what nnUNet uses at inference), read in the header of
    a .safetensors checkpoint (no weight loaded). None if not found (.pth checkpoint ...)"""
    import struct
    for fck in sorted(glob.glob(join(model_folder, 'fold_*', 'checkpoint_final.safetensors'))):
        try:
            with open(fck, 'rb') as f:
                header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
            conf = header.get('__metadata__', {}).get('configuration')
            return json.loads(conf) if conf and conf.startswith('"') else conf
        except Exception:
            continue
    return None


def _get_model_spacing(model_folder):
    """Target spacing of a model folder, without initializing the network : configuration of the checkpoint
    (as nnUNet), or else the one of the folder name (Trainer__Plans__configuration)."""
    configuration = _checkpoint_configuration(model_folder) or \
        os.path.basename(os.path.normpath(model_folder)).split('__')[-1]
    pm = PlansManager(join(model_folder, 'plans.json'))
    available = list(pm.plans['configurations'].keys())
    if configuration not in available:
        # folder not named Trainer__Plans__configuration (ex model v0.3 pred_DS108_LcsfP_Ano) : 3d_fullres
        if '3d_fullres' not in available:
            raise ValueError(f'{model_folder} : configuration not found in the folder name, and no 3d_fullres in '
                             f'the plans ({available})')
        configuration = '3d_fullres'
    return _model_spacing_before_transpose(pm, pm.get_configuration(configuration))


def _nnunet_version():
    try:
        from importlib.metadata import version
        return version('nnunetv2')
    except Exception:
        return 'unknown'


def nnunet_reads_safetensors():
    """True if the installed nnU-Net can load .safetensors checkpoints (nnU-Net >= 2.9). Feature test rather than a
    version test (a dev install of the nnU-Net master may report any version) : from 2.9 the default checkpoint of
    initialize_from_trained_model_folder is checkpoint_final.safetensors (with fallback on .pth)"""
    import inspect
    try:
        param = inspect.signature(nnUNetPredictor.initialize_from_trained_model_folder).parameters['checkpoint_name']
    except (KeyError, TypeError, ValueError):
        return False
    return isinstance(param.default, str) and param.default.endswith('.safetensors')


def check_nnunet_can_load(model_folder):
    """Clear error (instead of a FileNotFoundError on checkpoint_final.pth deep inside nnU-Net) when the model has
    .safetensors checkpoints only and the installed nnU-Net is too old to read them"""
    if glob.glob(join(model_folder, 'fold_*', 'checkpoint_*.pth')):
        return
    if not glob.glob(join(model_folder, 'fold_*', 'checkpoint_*.safetensors')):
        return
    if nnunet_reads_safetensors():
        return
    raise RuntimeError(
        f'The model {model_folder} has .safetensors checkpoints, which nnU-Net {_nnunet_version()} (installed in '
        f'{sys.prefix}) cannot read : nnU-Net >= 2.9 is needed (model 4 / v0.4 weights).\n'
        f'Upgrade nnU-Net in this environment with :\n    {NNUNET_SAFETENSORS_INSTALL}\n'
        f'(or reinstall SIAM with "pip install -e ." from the repository).\n'
        f'If nnU-Net is your own clone (pip install -e of nnUNet), update it to the current master instead.')


@contextmanager
def _no_random_init():
    """no random values for the weights of the networks built in this context (2 s per network) : they are all replaced
    by those of the checkpoint (strict load_state_dict)"""
    names = ['kaiming_normal_', 'kaiming_uniform_', 'uniform_', 'normal_', 'trunc_normal_']
    functions = {name: getattr(torch.nn.init, name) for name in names}
    try:
        for name in names:
            setattr(torch.nn.init, name, lambda tensor, *args, **kwargs: tensor)
        yield
    finally:
        for name, function in functions.items():
            setattr(torch.nn.init, name, function)


def _pin_once(params):
    """copy of a state dict in pinned memory, where the names of a same tensor still share it"""
    pinned = {}
    for v in params.values():
        key = (v.data_ptr(), v.shape, v.stride(), v.dtype)
        if key not in pinned:
            pinned[key] = v.cpu().pin_memory()
    return {k: pinned[(v.data_ptr(), v.shape, v.stride(), v.dtype)] for k, v in params.items()}


def _read_ahead(model_folder, folds):
    """ask the system to read the weights of a model (in the background, into its file cache)"""
    if not hasattr(os, 'posix_fadvise'):  # Linux only
        return
    for fold in folds:
        for f in glob.glob(join(model_folder, f'fold_{fold}', 'checkpoint_final.*')):
            fd = os.open(f, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            except OSError:  # not supported by this file system
                pass
            finally:
                os.close(fd)


class nnUNetPredictorSIAM(nnUNetPredictorStreaming or nnUNetPredictor):
    """
    - streaming inference of nnU-Net >= 2.9 : logits resampled and reduced to labels on the device, one plane at a time,
      instead of written to the RAM and sent to a worker. A single case is processed without any worker process.
      With save_probabilities, on MPS, or with an older nnU-Net : default inference
    - force_no_background : label 0 cannot be predicted (sub-regions)
    - CanonicalNiftiIO reader : no toCano_ file written on disk
    - zoom : 0 header spacing / >0 header spacing * zoom (per axis) / -1 auto zoom to the final tissue model spacing
    - predict_from_nnunet_arrays : in-memory inputs (sub-region crops)
    - save_highres : also save the segmentation at the model resolution (models at highres_spacing only)
    """
    force_no_background = False
    # -1e4 and not -inf : logits are float16 in nnUNet (max ~65504),
    # and -inf would give NaN when the logits are resampled (spline)
    BG_LOGIT = -1e4
    # streaming : float16 sum weighted by the gaussian (max 10). At most (8 tiles that nearly coincide, 5 folds)
    # 10 * 8 * 5 * 100 < 65504
    BG_LOGIT_TILE = -1e2
    zoom = 0
    auto_zoom_spacing = None    # zoom -1 : spacing of the final tissue model (set by nn_predict)
    zoom_highres_only = False   # zoom only for the models at the final tissue model spacing (set by nn_predict)
    tissue_spacing = None       # spacing of the final tissue model (set by nn_predict)
    save_highres = False        # toggled by nn_predict (False for the cascade low res stage)
    highres_spacing = None      # spacing of the final tissue model (set by nn_predict)
    highres_prefix = None
    fast = False                # toggled by nn_predict : tiles with little overlap (and head only for the cascade)
    next_model = {}             # model folder -> (model folder, folds) predicted after it (set by nn_predict)

    def _compute_spacing_zoom(self):
        """zoom > 0 : factor applied to the header spacing of each case (per axis)"""
        return float(self.zoom) if self.zoom > 0 else None

    def _compute_highres_prefix(self):
        if not self.save_highres or self.highres_spacing is None:
            return None
        model_spacing = _model_spacing_before_transpose(self.plans_manager, self.configuration_manager)
        if np.allclose(model_spacing, self.highres_spacing, atol=1e-3):
            print(f'high res output enabled ({self.highres_prefix})')
            return self.highres_prefix
        print(f'model spacing {model_spacing} != high res spacing {self.highres_spacing} : no high res output')
        return None

    def initialize_from_trained_model_folder(self, model_training_output_dir, *args, **kwargs):
        check_nnunet_can_load(model_training_output_dir)
        if nnUNetPredictorStreaming is not None:
            self.restore_head()  # state of the previous model
        with _no_random_init():
            if nnUNetPredictorStreaming is None:
                super().initialize_from_trained_model_folder(model_training_output_dir, *args, **kwargs)
            else:  # weights read in the background, during the preprocessing of the first case
                self.initialize_from_folder_base_trainer(model_training_output_dir, *args,
                                                         load_weights_in_background=True, **kwargs)
        if model_training_output_dir in self.next_model:
            _read_ahead(*self.next_model[model_training_output_dir])
        self.tile_step_size = 1.0 if self.fast else 0.5
        rw_name = self.plans_manager.plans['image_reader_writer']
        if rw_name not in COMPATIBLE_READERS:
            raise ValueError(f'reader {rw_name} : axis convention not checked with CanonicalNiftiIO')
        if self.dataset_json['file_ending'] != SEG_EXT:
            raise ValueError(f'file_ending {self.dataset_json["file_ending"]} != {SEG_EXT}')

        spacing_zoom = self._compute_spacing_zoom()
        auto_zoom_spacing = self.auto_zoom_spacing if self.zoom < 0 else None
        if self.zoom != 0 and self.zoom_highres_only:
            model_spacing = _model_spacing_before_transpose(self.plans_manager, self.configuration_manager)
            if not np.allclose(model_spacing, self.tissue_spacing, atol=1e-3):
                spacing_zoom = auto_zoom_spacing = None
                print(f'model spacing {self.configuration_manager.spacing} : input spacing from header '
                      f'(zoom only for the models at {self.tissue_spacing})')
        if spacing_zoom:
            print(f'model spacing {self.configuration_manager.spacing} : input spacing header spacing * {spacing_zoom:g}')
        elif auto_zoom_spacing:
            print(f'model spacing {self.configuration_manager.spacing} : input spacing auto zoomed to {auto_zoom_spacing}')
        self.plans_manager.plans['siam_spacing_zoom'] = spacing_zoom
        self.plans_manager.plans['siam_auto_zoom_spacing'] = auto_zoom_spacing
        self.plans_manager.plans['siam_highres_prefix'] = self._compute_highres_prefix()
        self.plans_manager.plans['siam_fast'] = self.fast
        self.plans_manager.__class__ = PlansManagerCanonical  # inject our reader/writer
        if torch_seg_resampling_settles_ties():  # before nnU-Net 2.9 the two resamplings do not give the same labels
            self.configuration_manager.__class__ = ConfigurationManagerSIAM

    @torch.inference_mode()  # needed : in-place modification of an "inference tensor"
    def predict_logits_from_preprocessed_data(self, data: torch.Tensor) -> torch.Tensor:
        prediction = super().predict_logits_from_preprocessed_data(data)
        if self.force_no_background:
            self._check_no_background()
            prediction[0] = self.BG_LOGIT
        return prediction

    def _check_no_background(self):
        if self.label_manager.has_regions:
            raise ValueError('force_no_background not compatible with a region-based model (sigmoid)')

    # ---- streaming inference (nnU-Net >= 2.9)
    def _one_hot_labels(self, x):
        """the last channel of the tiles, if it is the labels of the previous stage (see _load_and_preprocess_single_case),
        as one channel per label"""
        if x.shape[1] == determine_num_input_channels(self.plans_manager, self.configuration_manager, self.dataset_json):
            return x
        labels = torch.tensor(self.label_manager.foreground_labels, dtype=x.dtype, device=x.device).view(1, -1, *[1] * (x.ndim - 2))
        return torch.cat((x[:, :-1], (x[:, -1:] == labels).to(x.dtype)), dim=1)

    def _internal_maybe_mirror_and_predict(self, x):
        x = self._one_hot_labels(x)
        prediction = super()._internal_maybe_mirror_and_predict(x)
        if self.force_no_background and getattr(self, '_detached_head', None) is None:
            self._check_no_background()
            prediction[:, 0] = self.BG_LOGIT_TILE
        return prediction

    def _stacked_head(self, device):
        """output layer applied by the streaming inference, when the network returns its last features"""
        weight, bias = super()._stacked_head(device)
        if self.force_no_background:
            self._check_no_background()
            weight, bias = weight.clone(), bias.clone()
            weight[0], bias[0] = 0, self.BG_LOGIT
        return weight, bias

    def _predict_case(self, data, properties, slab_axis, ring_dtype, probabilities_file=None):
        """(segmentation on the input grid, segmentation at the model resolution or None)"""
        try:
            return self._predict_case_streaming(data, properties, slab_axis, ring_dtype)
        except torch.cuda.OutOfMemoryError:
            print('Not enough GPU memory for the streaming inference : default inference')
        torch.cuda.empty_cache()
        self.restore_head()
        logits = self.predict_logits_from_preprocessed_data(data).numpy()
        seg_highres = None
        if self.plans_manager.plans.get('siam_highres_prefix') is not None:
            seg_highres = _highres_labels(logits, self.label_manager)
        return convert_predicted_logits_to_segmentation_with_correct_shape(
            logits, self.plans_manager, self.configuration_manager, self.label_manager, properties), seg_highres

    def _predict_case_streaming(self, data, properties, slab_axis, ring_dtype):
        if self.plans_manager.plans.get('siam_highres_prefix') is None:
            return super()._predict_case(data, properties, slab_axis, ring_dtype), None
        shape = tuple(data.shape[1:])
        input_grid = _InputGridSegmentation(self, properties, shape)
        model_grid = dict(properties, spacing=_model_spacing_before_transpose(self.plans_manager,
                                                                              self.configuration_manager),
                          shape_after_cropping_and_before_resampling=shape, shape_before_cropping=shape,
                          bbox_used_for_cropping=[[0, n] for n in shape])
        seg_highres = self._predict_and_export_streaming(data, model_grid, slab_axis, ring_dtype, input_grid)
        # _save_highres : axis order of the model
        return input_grid.result(), seg_highres.transpose(self.plans_manager.transpose_forward)

    def _internal_get_data_iterator_from_lists_of_filenames(self, *args, **kwargs):
        return self._single_case(preprocess_fromfiles_save_to_queue, *args) or \
            super()._internal_get_data_iterator_from_lists_of_filenames(*args, **kwargs)

    def get_data_iterator_from_raw_npy_data(self, images, segs_from_prev_stage, properties, truncated_ofname,
                                            num_processes=3):
        return self._single_case(preprocess_fromnpy_save_to_queue, images, segs_from_prev_stage, properties,
                                 truncated_ofname, num_processes) or \
            super().get_data_iterator_from_raw_npy_data(images, segs_from_prev_stage, properties, truncated_ofname,
                                                        num_processes)

    def _place_fold_weights(self):
        """
        As nnU-Net (weights of the folds in pinned memory), but each tensor is copied once : the networks give several
        names to the same weights (the decoder also holds the encoder), 7.2 GB in all for 5 folds instead of 1.9 GB.
        One thread per fold : most of the time is spent waiting for the pages of the files
        """
        params = self.list_of_parameters
        if (len(params) < 2 or self.device.type != 'cuda' or self.fold_weights_on_device
                or len(self.configuration_manager.patch_size) != 3
                or all(v.is_pinned() for p in params for v in p.values())):
            return super()._place_fold_weights()
        with ThreadPoolExecutor(len(params)) as pool:
            self.list_of_parameters = list(pool.map(_pin_once, params))

    def _single_case(self, preprocess_fn, inputs, *args):
        """(function of the nnU-Net preprocessing workers, its arguments) if there is one case only, else None"""
        if nnUNetPredictorStreaming is not None and len(inputs) == 1:
            return preprocess_fn, (inputs, *args[:-1])  # without num_processes

    def _load_and_preprocess_single_case(self, load_fn, case):
        """
        what a preprocessing worker does, called by nnU-Net in a thread. The labels of the previous stage (cascade) stay
        in one channel : _one_hot_labels gives the network one channel per label, on the device and for one tile at a time
        """
        t = time.perf_counter()
        preprocess_fn, inputs = case
        if preprocess_fn is preprocess_fromfiles_save_to_queue and inputs[1] is not None and inputs[1][0] is not None:
            preprocessor = self.configuration_manager.preprocessor_class(verbose=self.verbose_preprocessing)
            data, labels, properties = preprocessor.run_case(inputs[0][0], inputs[1][0], self.plans_manager,
                                                             self.configuration_manager, self.dataset_json)
            return np.concatenate((data, labels), dtype=np.float32), properties, time.perf_counter() - t
        items = queue.Queue()
        preprocess_fn(*inputs, self.plans_manager, self.dataset_json, self.configuration_manager, items,
                      threading.Event(), threading.Event(), self.verbose_preprocessing)
        item = items.get_nowait()
        return item['data'].numpy(), item['data_properties'], time.perf_counter() - t

    def predict_from_data_iterator(self, data_iterator, save_probabilities=False, num_processes_segmentation_export=1):
        if nnUNetPredictorStreaming is None:
            return super().predict_from_data_iterator(data_iterator, save_probabilities,
                                                      num_processes_segmentation_export)
        single_case = isinstance(data_iterator, tuple)
        # default inference : npz files on the input grid, or MPS (streaming inference not tested there)
        if save_probabilities or self.device.type == 'mps':
            self._ensure_weights()
            if single_case:
                data, properties, _ = self._load_and_preprocess_single_case(None, data_iterator)
                data_iterator = [dict(data=torch.from_numpy(data), data_properties=properties,
                                      ofile=data_iterator[1][-1][0])]
            return super().predict_from_data_iterator(data_iterator, save_probabilities,
                                                      num_processes_segmentation_export)
        export_kwargs = dict(plans_manager=self.plans_manager, file_ending=self.dataset_json['file_ending'])
        if single_case:
            output_file = data_iterator[1][-1][0]
            print(f'\nPredicting {os.path.basename(output_file)}')
            return [self.predict_single_case_streaming(data_iterator, output=output_file,
                                                       export_fn=_export_segmentation_siam,
                                                       export_kwargs=export_kwargs)]
        return self.predict_from_data_iterator_streaming(data_iterator, export_fn=_export_segmentation_siam,
                                                         export_kwargs=export_kwargs,
                                                         num_processes_export=num_processes_segmentation_export)

    def _save_output_jsons(self, output_folder):
        maybe_mkdir_p(output_folder)
        save_json(self.dataset_json, join(output_folder, 'dataset.json'), sort_keys=False)
        save_json(self.plans_manager.plans, join(output_folder, 'plans.json'), sort_keys=False)

    def predict_from_files_and_prev_seg(self, list_of_lists, seg_from_prev_stage_files, output_files_truncated,
                                        save_probabilities, num_processes_preprocessing,
                                        num_processes_segmentation_export):
        """
        predict_from_files with an explicit list of previous stage segmentations
        (avoids nnUNet caseid deduction by truncation, and therefore the symlinks)
        """
        self._save_output_jsons(os.path.dirname(output_files_truncated[0]))
        todo = [i for i, o in enumerate(output_files_truncated)
                if not _output_done(o, save_probabilities)]  # overwrite=False
        if len(todo) == 0:
            print('second cascade stage : all outputs exist, skipping')
            return
        data_iterator = self._internal_get_data_iterator_from_lists_of_filenames(
            [list_of_lists[i] for i in todo], [seg_from_prev_stage_files[i] for i in todo],
            [output_files_truncated[i] for i in todo], num_processes_preprocessing)
        return self.predict_from_data_iterator(data_iterator, save_probabilities, num_processes_segmentation_export)

    def predict_from_nnunet_arrays(self, arrays, siam_stuffs, output_files_truncated,
                                   num_processes_preprocessing, num_processes_segmentation_export,
                                   save_probabilities=False):
        """In-memory inputs (output of _tio_to_nnunet) : nothing written on disk except the predictions
        (and the probabilities .npz/.pkl if save_probabilities, converted later by _convert_proba_to_nifti)."""
        self._save_output_jsons(os.path.dirname(output_files_truncated[0]))  # needed by regroup_regions
        spacing_zoom = self.plans_manager.plans.get('siam_spacing_zoom')
        auto_zoom_spacing = self.plans_manager.plans.get('siam_auto_zoom_spacing')
        properties = [{'spacing': _input_spacing(st['native_spacing'], spacing_zoom, auto_zoom_spacing),
                       'siam_stuff': st} for st in siam_stuffs]
        # same memory layout with and without worker processes : the rounding of the normalization depends on it
        arrays = [np.ascontiguousarray(a) for a in arrays]
        return self.predict_from_list_of_npy_arrays(
            arrays, None, properties, output_files_truncated,
            num_processes=num_processes_preprocessing,
            save_probabilities=save_probabilities,
            num_processes_segmentation_export=num_processes_segmentation_export)


def get_nn_predictor(
        use_tta: bool = False,
        device: torch.device = torch.device('cuda'),
        verbose: bool = False,
        zoom=0,
):
    os.environ['nnUNet_compile'] = 'F'
    # nnUNet only honours perform_everything_on_device on CUDA, and prints
    # the same warning unconditionally on non-CUDA devices regardless of the
    # value we pass. Silence just that one line here.
    with _filter_stdout(['perform_everything_on_device=True is only supported for cuda']):
        predictor = nnUNetPredictorSIAM(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=use_tta,
            perform_everything_on_device=(device.type == 'cuda'),
            device=device,
            verbose=verbose,
            verbose_preprocessing=verbose
        )
    predictor.zoom = zoom
    return predictor


# ============================================================================
# General utilities
# ============================================================================
def _split_ext(fname):
    """Return (extension, name_without_extension) for .nii or .nii.gz"""
    fname_ext = '.nii.gz' if fname.endswith('.nii.gz') else '.nii'
    return fname_ext, fname[:-len(fname_ext)]


def _get_model_type(folder_with_parameter_files):
    """
    'simple'            : str
    'subregion'         : [tissue_model, [region_models...]]
    'cascade'           : [lowres_model, fullres_model]
    'cascade_subregion' : [[lowres_model, fullres_model], [region_models...]]
    """
    if not isinstance(folder_with_parameter_files, list):
        return 'simple'
    first, second = folder_with_parameter_files[0], folder_with_parameter_files[1]
    if isinstance(first, list):
        if not isinstance(second, list):
            raise ValueError('cascade_subregion : second element must be a list of region models')
        return 'cascade_subregion'
    if isinstance(second, list):
        return 'subregion'
    return 'cascade'


def _proba_name(output_file):
    """probabilities nifti (without extension) of a prediction (without extension)"""
    return addprefixtofilenames(output_file, 'proba_')[0]


def _output_done(output_file, save_proba=False):
    """prediction exists (and its probabilities nifti if save_proba : otherwise it is predicted again)"""
    return os.path.isfile(output_file + SEG_EXT) and \
        (not save_proba or os.path.isfile(_proba_name(output_file) + SEG_EXT))


def _outputs_exist(model_folder, output_files, save_proba=False):
    """
    True if all the predictions (output_files without extension) already exist (and their probabilities if
    save_proba) : the model is then not loaded.
    The model json files (needed by the next steps and regroup_regions) are copied next to the outputs,
    as nnUNet does when it runs.
    """
    if not all(_output_done(o, save_proba) for o in output_files):
        return False
    for dout in {os.path.dirname(o) for o in output_files}:
        for fjson in ('dataset.json', 'plans.json'):
            shutil.copyfile(join(model_folder, fjson), join(dout, fjson))
    print(f'all {len(output_files)} outputs exist (ex {output_files[0]}{SEG_EXT}), skipping model {model_folder}')
    return True


def _run_prediction(predictor, model_folder, folds, input_files_lists, output_files,
                    save_probabilities, num_processes_preprocessing, num_processes_segmentation_export,
                    folder_with_segs_from_prev_stage=None):
    if _outputs_exist(model_folder, output_files, save_probabilities):
        return
    # only the missing outputs (nnUNet overwrite=False would also redo the done ones whose npz was converted)
    todo = [i for i, o in enumerate(output_files) if not _output_done(o, save_probabilities)]
    predictor.initialize_from_trained_model_folder(model_folder, folds)
    predictor.predict_from_files(
        [input_files_lists[i] for i in todo],
        [output_files[i] for i in todo],
        save_probabilities=save_probabilities,
        overwrite=True,
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export,
        folder_with_segs_from_prev_stage=folder_with_segs_from_prev_stage,
        num_parts=1,
        part_id=0
    )


def _convert_proba_to_nifti(output_files):
    """
    npz probabilities are in canonical array space : same back-transformation as write_seg.
    Sub-regions : the probabilities are on the cropped grid (as the region prediction), and restricted to the
    tissue mask as the segmentation in write_seg (outside the mask : background probability 1, others 0).
    """
    print(f'converting proba npz, in nifti')
    n_exist, no_proba = 0, []
    for fo in output_files:
        fprob1, fprob2 = fo + '.npz', fo + '.pkl'
        if not os.path.isfile(fprob1):
            if os.path.isfile(_proba_name(fo) + SEG_EXT):
                n_exist += 1  # already converted (previous run : prediction skipped)
            else:
                no_proba.append(fo)  # should not happen : missing probas are predicted again
            continue
        st = load_pickle(fprob2)['siam_stuff']
        proba = np.load(fprob1)['probabilities']  # (c, z, y, x)
        mask = st.get('tissue_mask')  # (z, y, x) bool, sub-regions only
        if mask is not None:
            if mask.shape != proba.shape[1:]:
                raise ValueError(f'tissue mask shape {mask.shape} != probabilities shape {proba.shape[1:]} for {fo}')
            proba = proba * mask[None]
            proba[0] += (~mask).astype(proba.dtype)  # background outside the mask
        proba = proba.transpose((0, 3, 2, 1))  # (c,z,y,x) -> (c,x,y,z)
        il = tio.LabelMap(tensor=torch.from_numpy(np.ascontiguousarray(proba)), affine=st['canonical_affine'])
        fonew = _proba_name(fo)
        _canonical_to_original(il, st).save(f'{fonew}{SEG_EXT}')
        os.remove(fprob1)
        os.remove(fprob2)
    if n_exist:
        print(f'{n_exist} proba files already exist, skipped')
    if no_proba:
        print(f'WARNING {len(no_proba)} proba files missing, ex {no_proba[0]}.npz')


def _cleanup_json_files(output_files, out_prefix):
    # may fail if two single file predictions run in the same folder : not a big deal
    try:
        dout = os.path.dirname(output_files[0])
        os.replace(join(dout, 'dataset.json'), join(dout, f'label_{out_prefix}.json'))
        os.remove(join(dout, 'plans.json'))
        os.remove(join(dout, 'predict_from_raw_data_args.json'))
    except Exception:
        pass


def _get_num_processes(num_process, n_files, device):
    n = max(1, min(num_process, n_files))  # no need for more workers than cases
    if device.type == 'cpu':
        n = max(1, min(n, 2))  # the network already uses all threads
    return n, n  # (preprocessing, export)


# ============================================================================
# Inputs / outputs
# ============================================================================
@dataclass
class _IOFiles:
    input_is_file: bool
    input_files: list   # original input files (never modified, no more toCano_)
    output_files: list  # final tissue predictions, WITHOUT extension (nnUNet appends .nii.gz)
    out_prefix: str


LOWRES_SUFFIX = '_res1mm_'  # added to the output prefix with --lowres : no file shared with the default prediction


def _resolve_output_dir(input_file_or_folder, output_option, out_prefix, suffix=''):
    """Output folder and output prefix from the -o option (+ suffix, ex '_res1mm_' for --lowres).

    - None             : <input folder>/<out_prefix>
    - relative string  : appended to the prefix -> <input folder>/<out_prefix><output_option>
    - absolute path    : used as the output folder, prefix unchanged
    (<input folder> is the parent folder when the input is a file)
    """
    if output_option:
        output_option = os.path.expanduser(output_option)
        if os.path.isabs(output_option):
            return os.path.normpath(output_option), out_prefix + suffix
        out_prefix += output_option
    out_prefix += suffix
    if os.path.isdir(input_file_or_folder):
        input_dir = input_file_or_folder
    else:
        input_dir = get_parent_path(input_file_or_folder)[0]
    folder = out_prefix.rstrip('_') if suffix else out_prefix  # siamV04_res1mm (folder) / siamV04_res1mm_ (prefix)
    return join(input_dir, folder), out_prefix


def _resolve_input_output(input_file_or_folder, output_file_or_folder, out_prefix, suffix=''):
    """Return an _IOFiles, or None if no input file is found."""
    if not input_file_or_folder.startswith('/'):
        input_file_or_folder = join(os.path.curdir, input_file_or_folder)

    if os.path.isdir(input_file_or_folder):
        # ignore files generated by this script (toCano_ from older versions, outputs, probas)
        excluded_prefix = ('toCano_', out_prefix, 'proba_')
        input_files = [f for f in gfile(input_file_or_folder, '.*nii')
                       if not os.path.basename(f).startswith(excluded_prefix)]
    else:
        input_files = [input_file_or_folder]
    output_file_or_folder, out_prefix = _resolve_output_dir(input_file_or_folder, output_file_or_folder, out_prefix,
                                                            suffix)

    if len(input_files) == 0:
        return None
    maybe_mkdir_p(output_file_or_folder)

    output_files = [join(output_file_or_folder, f'{out_prefix}{_split_ext(os.path.basename(i))[1]}')
                    for i in input_files]
    if len(set(output_files)) != len(output_files):  # ex : a.nii and a.nii.gz in the same folder
        raise ValueError(f'duplicate output names : {output_files}')

    # outputs always go in a dedicated sub-folder, so it is handled as a folder input
    return _IOFiles(False, input_files, output_files, out_prefix)


def _get_first_stage_paths(output_files, input_is_file, out_prefix, fname_noext):
    """Intermediate folder + names of the first stage predictions (Pre_*), without extension."""
    diroutput = os.path.dirname(output_files[0])
    if not input_is_file:
        dirout1 = diroutput
    else:
        dirout1 = os.path.join(diroutput, f'region_{out_prefix}_{fname_noext}')
    maybe_mkdir_p(dirout1)

    output_files_first_stage = []
    for oo in output_files:
        file_basname = os.path.basename(oo)[len(out_prefix):]
        output_files_first_stage.append(os.path.join(dirout1, f'Pre_{out_prefix}{file_basname}'))
    return dirout1, output_files_first_stage


# ============================================================================
# nnUNet cascade : second stage (full res)
# ============================================================================
def _predict_cascade_fullres(predictor, model_folder, folds, input_files, output_files_first_stage,
                             output_files, save_proba,
                             num_processes_preprocessing, num_processes_segmentation_export, fast=False):
    if _outputs_exist(model_folder, output_files, save_proba):
        return
    print(f"runing second cascade on {len(input_files)} first input {input_files[0]}, output {output_files[0]}")
    predictor.fast = fast
    predictor.initialize_from_trained_model_folder(model_folder, folds)
    predictor.fast = False
    predictor.predict_from_files_and_prev_seg(
        [[f] for f in input_files],
        [f + SEG_EXT for f in output_files_first_stage],
        output_files,
        save_probabilities=save_proba,
        num_processes_preprocessing=num_processes_preprocessing,
        num_processes_segmentation_export=num_processes_segmentation_export)


# ============================================================================
# Sub-regions
# ============================================================================
def _load_tissue_labels(tissue_seg_files):
    fjson = gfile(get_parent_path(tissue_seg_files)[0], 'dataset.json')[0]
    with open(fjson) as f:
        dsj = json.load(f)
    return dsj['labels']


def _get_region_names(region_model_folders, name_from_level=2, old_dir_names=False):
    """region (tissue) names and output folder names (reg_Thal, reg_GM_Allen ... see paths.region_dir_name)
    old_dir_names : the folder names of the previous versions (pred_reg_Thal_vascular_P4 ...) instead"""
    sub_model_name = get_parent_path(region_model_folders, name_from_level)[1]
    region, region_dir = [], []
    for DSname in sub_model_name:
        ind_underscore = [m.start() for m in re.finditer('_', DSname)]
        region_name = DSname[ind_underscore[0] + 1:ind_underscore[1]]
        if region_name == "reg":  # new naming convention
            region_name = DSname[ind_underscore[1] + 1:ind_underscore[2]]
        if region_name == 'deep':  # quick fix for region deep_nuclei
            region_name = 'deep_nuclei'

        region.append(region_name)
        region_dir.append('pred_' + DSname[ind_underscore[0] + 1:] if old_dir_names else region_dir_name(DSname))
    return region, region_dir


def _region_pred_name(region_dir, input_file, out_prefix):
    """Final region prediction, WITHOUT extension (name expected by regroup_regions)."""
    return os.path.join(region_dir, f'{out_prefix}' + _split_ext(os.path.basename(input_file))[1])


def _region_labels(reg, dic_lab):
    """Tissue labels defining the region mask (None for Lesion : whole image)."""
    if reg == "Lesion":
        return None
    if reg == 'Thal' and "Striatum" in dic_lab:  # quick hack for model 4040 -> thal contains striatum and RU
        return [dic_lab['Thal'], dic_lab['Striatum'], dic_lab['RU']]
    return [dic_lab[reg]]


def _prepare_region_case(ti, il, reg, dic_lab, crop_to_mask=True, min_voxels=1000, highres_tissue_file=None):
    """
    In-memory input of one region model for one subject.
    ti : input image, il : tissue segmentation (same grid, original orientation)
    highres_tissue_file : high res tissue prediction, used to mask the high res region output
    Returns (array (c, z, y, x), siam_stuff) or None if the region mask is too small.
    Crops are done in the original orientation, then canonicalized as by the file reader.
    """
    labels = _region_labels(reg, dic_lab)
    data = il.data > 0 if labels is None else _label_mask(il.data, labels)
    if data.sum() < min_voxels:
        print(f"region {reg} : mask too small ({int(data.sum())} < {min_voxels} voxels), skipping")
        return None

    if labels is None:  # Lesion : whole image, second input is the tissue segmentation, no tissue mask
        arr, st = _tio_to_nnunet([ti, il])
        return arr, st

    iout = tio.LabelMap(tensor=data.to(torch.uint8), affine=il.affine)
    images = [ti, iout]
    if crop_to_mask:
        suj = tio.Subject({'t1': ti, 'lab': iout})
        tc = tio.Compose([tio.CropOrPad(mask_name='lab'), tio.Pad(4), tio.EnsureShapeMultiple(2)])
        sujt = tc(suj)
        images = [sujt.t1, sujt.lab]
    arr, st = _tio_to_nnunet(images)
    st['tissue_mask'] = arr[1] > 0  # applied in CanonicalNiftiIO.write_seg
    if highres_tissue_file is not None:
        st['highres_mask'] = dict(file=highres_tissue_file, labels=labels)  # applied in _export_highres
    return arr, st


def _predict_subregions(predictor, region_model_folders, region_folds, input_files, tissue_seg_files,
                        dirout1, num_processes_preprocessing, num_processes_segmentation_export,out_prefix,
                        crop_to_mask=True, min_voxels=1000, max_subjects_in_memory=20, save_proba=False,
                        fast=False):
    """
    fast : tiles with little overlap, except for the Lesion model (its output depends too much on the tiles)
    save_proba : also save the probabilities of the region models (npz, converted by _convert_proba_to_nifti
                 into proba_<prediction name> in the region folder)
    tissue_seg_files : tissue segmentations (without extension) used to define the masks
                       (Pre_* for case 2, cascade full res output for case 4)
    Region inputs are built in memory (nothing written except the predictions).
    Region predictions are written in the original orientation, on the cropped grid
    (regroup_regions resamples them to the tissue grid).
    """
    dic_lab = _load_tissue_labels(tissue_seg_files)
    region, region_dir = _get_region_names(region_model_folders)
    dirout_list = [os.path.join(dirout1, f'{reg}') for reg in region_dir]
    # outputs of the previous versions (pred_reg_*_P4 ...) are not reused : predicted again in the new folders
    for old, new in zip(_get_region_names(region_model_folders, old_dir_names=True)[1], region_dir):
        if old != new and os.path.isdir(os.path.join(dirout1, old)):
            print(f'WARNING old region folder {old} not used (region outputs now in {new}) : '
                  f'rename it to {new} to reuse its predictions, or delete it')

    # subjects processed by chunks to bound memory (Lesion inputs are whole images)
    for start in range(0, len(input_files), max_subjects_in_memory):
        cases = [[] for _ in region]  # cases[ii] = [(subj_idx, array, siam_stuff), ...]
        n_small = [0 for _ in region]  # subjects skipped because the region mask is too small
        for k in range(start, min(start + max_subjects_in_memory, len(input_files))):
            todo = [ii for ii in range(len(region))
                    if not _output_done(_region_pred_name(dirout_list[ii], input_files[k], out_prefix), save_proba)]
            if len(todo) == 0:
                continue
            ti = tio.ScalarImage(input_files[k])
            il = tio.LabelMap(tissue_seg_files[k] + SEG_EXT)
            ti.load(), il.load()  # read once for all regions
            il.affine = ti.affine # RRR not sure why there are sometime tiny error on the affine
            highres_tissue_file = None
            if predictor.save_highres and predictor.highres_prefix is not None:
                highres_tissue_file = _highres_name(tissue_seg_files[k], predictor.highres_prefix) + SEG_EXT
            for ii in todo:
                case = _prepare_region_case(ti, il, region[ii], dic_lab, crop_to_mask, min_voxels,
                                            highres_tissue_file)
                if case is None:
                    n_small[ii] += 1
                else:
                    cases[ii].append((k, *case))

        for ii, (mfolder, efold) in enumerate(zip(region_model_folders, region_folds)):
            if len(cases[ii]) == 0:
                if n_small[ii] == 0:
                    print(f'region {region[ii]} : nothing to predict (already done)')
                else:
                    print(f'region {region[ii]} : nothing to predict (mask too small)')
                continue
            print(f"predicting subregion {region[ii]} on {len(cases[ii])} subjects")
            predictor.force_no_background = region[ii] != "Lesion"
            predictor.fast = fast and region[ii] != "Lesion"
            try:
                predictor.initialize_from_trained_model_folder(mfolder, efold)
                predictor.predict_from_nnunet_arrays(
                    [c[1] for c in cases[ii]],
                    [c[2] for c in cases[ii]],
                    [_region_pred_name(dirout_list[ii], input_files[c[0]], out_prefix) for c in cases[ii]],
                    num_processes_preprocessing, num_processes_segmentation_export,
                    save_probabilities=save_proba)
            finally:
                predictor.force_no_background = predictor.fast = False  # do not pollute the next predictions
        del cases

    region_output_files = [_region_pred_name(d, f, out_prefix) for d in dirout_list for f in input_files]
    return dict(dic_lab=dic_lab, region=region, dirout_list=dirout_list, region_output_files=region_output_files)


# ============================================================================
# Main functions
# ============================================================================
def nn_predict(
        input_file_or_folder: str,
        output_file_or_folder: str,
        device: torch.device = torch.device('cuda'),
        num_model: int = 1,
        nb_fold: int = 0,
        regions='all',
        lowres: bool = False,
        zoom=0,
        verbose: bool = False,
        num_process=8,
        save_proba=False,
        save_highres=False,
        zoom_highres_only=False,
        do_merge_regions=False,
        do_slicer_scene=False,
        fast=False,
):
    """
    regions : list of region names (ex ['CSF', 'GM_allen', 'WM']), 'all' : all regions, [] : no region
    lowres  : (model 4) no second cascade stage : the low res (1mm) tissue model, then the regions (if any)
              from this 1mm tissue segmentation. '_res1mm_' is added to the output prefix
    nb_fold : only the first nb_fold folds of each model (0 : all), only those are downloaded
    zoom :
        0  : spacing from the nifti header
        >0 : spacing = nifti header spacing * zoom (per axis, so anisotropic inputs keep their
             anisotropy), for all models. The image is not resliced : zoom > 1 enlarges the head
        -1 : auto zoom, for each case : zoom = spacing of the final tissue model / real voxel size
             (0.5mm for model 4, 1mm with lowres, 0.75mm for models 2 and 3), applied to all the models :
             the final tissue model sees the image at exactly its spacing (no resampling).
             Only for isotropic voxels (AUTO_ZOOM_ISOTROPY_TOL) and a zoom in AUTO_ZOOM_RANGE,
             otherwise ValueError (checked for all the inputs before the prediction)
    zoom_highres_only :
        if True (option --zoom_highres_only), the zoom (> 0 or -1) is only applied to the models at the spacing of the
        final tissue model (ex model 4 : 0.5mm cascade stage and 0.5mm region models), the other models (ex 1mm first
        cascade stage) see the header spacing
    do_merge_regions :
        if True (option --regroup_regions), regroup_regions is run at the end of the prediction
        (only for models with sub-regions)
    do_slicer_scene :
        if True (option --slicer_scene), 3D Slicer scenes are written at the end of the prediction (after
        regroup_regions), in the sub-folder slicer_scene of the output folder (see SIAMpred/slicer_scene.py)
    fast :
        if True (option --fast), tiles with as little overlap as possible instead of one half, for the second stage of the
        cascade (on the head only, not the whole field of view) and the region models (not Lesion). Same folds
    save_highres :
        also save the predictions at the resolution of the final tissue model (prefix r05_, r075_ ...)
        for the final tissue model and the region models at the same resolution
        (not the cascade low res stage)
    """
    if num_model == 0:  # -m 0 : the default model, model 4
        num_model = 4
    if do_merge_regions and num_model == 4:  # error before downloading anything (models listed only)
        _check_regroup_regions(get_model_path_and_fold(num_model, regions, nb_fold, lowres=lowres, download=False)[0])
    folder_with_parameter_files, existing_fold, out_prefix = get_model_path_and_fold(num_model, regions, nb_fold, lowres=lowres)
    if do_merge_regions:
        _check_regroup_regions(folder_with_parameter_files)
    if not input_file_or_folder.startswith('/'):
        input_file_or_folder = join(os.path.curdir, input_file_or_folder)

    model_type = _get_model_type(folder_with_parameter_files)
    print(f"save PROBA is {save_proba}  (model type: {model_type})")

    # ---- models
    first_model = fullres_model = region_models = None
    first_fold = fullres_fold = region_folds = None
    if model_type == 'cascade_subregion':
        (first_model, fullres_model), region_models = folder_with_parameter_files
        (first_fold, fullres_fold), region_folds = existing_fold
    elif model_type == 'cascade':
        first_model, fullres_model = folder_with_parameter_files
        first_fold, fullres_fold = existing_fold
    elif model_type == 'subregion':
        first_model, region_models = folder_with_parameter_files
        first_fold, region_folds = existing_fold
    if model_type == 'simple':
        tissue_model = folder_with_parameter_files
    elif 'cascade' in model_type:
        tissue_model = fullres_model
    else:
        tissue_model = first_model

    # ---- inputs / outputs
    io_files = _resolve_input_output(input_file_or_folder, output_file_or_folder, out_prefix,
                                     LOWRES_SUFFIX if lowres else "")
    if io_files is None:
        print(f"no file found in {input_file_or_folder} ... so nothing done ....")
        return
    out_prefix = io_files.out_prefix
    input_files = io_files.input_files
    output_files = io_files.output_files  # without extension

    if zoom < 0 and zoom != -1:
        raise ValueError(f'zoom {zoom} : must be 0 (header spacing), > 0 (header spacing * zoom) or -1')
    if zoom > 0 and not 0.7 <= zoom <= 1.3:
        print(f'WARNING zoom {zoom:g} outside [0.7 1.3], the scaling range used for the training of the models')
    predictor = get_nn_predictor(use_tta=False, device=device, verbose=verbose, zoom=zoom)
    models = [(first_model, first_fold), (fullres_model, fullres_fold), *zip(region_models or [], region_folds or [])]
    models = [m for m in models if m[0] is not None]
    predictor.next_model = {folder: following for (folder, _), following in zip(models, models[1:])}
    if zoom_highres_only and zoom != 0:
        predictor.zoom_highres_only = True
        predictor.tissue_spacing = _get_model_spacing(tissue_model)
        if model_type not in ('cascade', 'cascade_subregion'):
            raise ValueError('--zoom_highres_only : no effect with a single resolution model (models 0-3, --lowres) : '
                             'use --zoom alone')
        print(f'zoom only for the models at the spacing of the final tissue model {predictor.tissue_spacing}')
    if zoom < 0:
        predictor.auto_zoom_spacing = _get_model_spacing(tissue_model)
        print(f'zoom -1 : auto zoom to the spacing of the final tissue model {predictor.auto_zoom_spacing}')
        # check all the inputs before predicting anything (header read only)
        errors = []
        for f in input_files:
            try:
                _auto_zoom(tio.ScalarImage(f).spacing, predictor.auto_zoom_spacing, os.path.basename(f) + ' ')
            except ValueError as e:
                errors.append(str(e))
        if errors:
            raise ValueError('\n'.join(errors))
    if save_highres:
        predictor.highres_spacing = _get_model_spacing(tissue_model)
        predictor.highres_prefix = _highres_prefix(predictor.highres_spacing)
        print(f'high res spacing (tissue model) {predictor.highres_spacing}, prefix {predictor.highres_prefix}')
    predictor.save_highres = save_highres
    fname_noext = _split_ext(os.path.basename(input_files[0]))[1]

    num_processes_preprocessing, num_processes_segmentation_export = \
        _get_num_processes(num_process, len(output_files), device)
    print(f'num process {num_processes_preprocessing} / {num_processes_segmentation_export}  (preproc/export)')

    # no sub-regions : nothing to regroup
    do_merge_regions = do_merge_regions and model_type in ('subregion', 'cascade_subregion')

    region_output_files = []  # region predictions (without extension) : probabilities with save_proba
    tissue_proba_files = output_files  # tissue predictions made with save_proba (Pre_* for model 2)
    # ---- prediction
    if model_type == 'simple':
        _run_prediction(predictor, folder_with_parameter_files, existing_fold,
                        [[i] for i in input_files], output_files, save_proba,
                        num_processes_preprocessing, num_processes_segmentation_export)
    else:
        dirout1, output_files_first_stage = _get_first_stage_paths(
            output_files, io_files.input_is_file, out_prefix, fname_noext)

        if 'cascade' in model_type:
            # first stage (low res) -> first_stage_pred/Pre_* (save_proba and save_highres discarded)
            output_files_first_stage = addprefixtofilenames(output_files_first_stage, 'first_stage_pred/')
            predictor.save_highres = False
            _run_prediction(predictor, first_model, first_fold,
                            [[i] for i in input_files], output_files_first_stage, False,
                            num_processes_preprocessing, num_processes_segmentation_export)
            predictor.save_highres = save_highres
            # second stage (full res) -> output_files
            _predict_cascade_fullres(predictor, fullres_model, fullres_fold, input_files,
                                     output_files_first_stage, output_files, save_proba,
                                     num_processes_preprocessing, num_processes_segmentation_export, fast=fast)
        else:
            # first stage (tissue) -> Pre_*
            # model 4 --lowres (no second cascade stage) : the 1mm tissue is the final tissue output (same
            # names as the complete prediction, so that regroup_regions works the same way)
            if lowres:
                output_files_first_stage = output_files
            _run_prediction(predictor, first_model, first_fold,
                            [[i] for i in input_files], output_files_first_stage, save_proba,
                            num_processes_preprocessing, num_processes_segmentation_export)
            tissue_proba_files = output_files_first_stage

        # sub-regions
        if model_type in ('subregion', 'cascade_subregion'):
            # case 2 : masks from Pre_* ; case 4 : from the cascade full res output
            tissue_seg_files = output_files_first_stage if model_type == 'subregion' else output_files
            res = _predict_subregions(predictor, region_models, region_folds, input_files, tissue_seg_files, dirout1,
                                      num_processes_preprocessing, num_processes_segmentation_export, out_prefix,
                                      save_proba=save_proba, fast=fast)
            region_output_files = res['region_output_files']

    # ---- post-processing
    if lowres:  # the 1mm tissue is predicted directly in the output folder : nnUNet leaves its args json there
        fargs = join(os.path.dirname(output_files[0]), 'predict_from_raw_data_args.json')
        if os.path.isfile(fargs):
            os.remove(fargs)
    if save_proba:
        _convert_proba_to_nifti(tissue_proba_files + region_output_files)

    if do_merge_regions:
        regroup_regions(input_file_or_folder, output_file_or_folder, num_model, regions=regions, lowres=lowres)

    if do_slicer_scene:
        slicer_scenes(input_file_or_folder, output_file_or_folder, num_model, regions=regions, lowres=lowres)

    if io_files.input_is_file:  # otherwise keep the json files in the output folder
        _cleanup_json_files(output_files, out_prefix)


def slicer_scenes(
        input_file_or_folder: str,
        output_file_or_folder: str,
        num_model: int = 1,
        regions='all',
        lowres: bool = False,
):
    """
    3D Slicer scenes (.mrml) in <output folder>/slicer_scene (see SIAMpred/slicer_scene.py), per input file :
    <name>_all_region.mrml (tissue + sub-region predictions of the -r regions as segmentations, in folders) and,
    if regrouped, <name>.mrml (All_lab_*). Nothing is predicted : the scenes only refer to the existing outputs.
    """
    from SIAMpred.slicer_scene import write_scenes
    # download=False : only the output prefix and the model type are needed
    folder_with_parameter_files, _, out_prefix = get_model_path_and_fold(num_model, regions, lowres=lowres,
                                                                         download=False)
    model_type = _get_model_type(folder_with_parameter_files)
    if not input_file_or_folder.startswith('/'):
        input_file_or_folder = join(os.path.curdir, input_file_or_folder)
    io_files = _resolve_input_output(input_file_or_folder, output_file_or_folder, out_prefix,
                                     LOWRES_SUFFIX if lowres else '')
    if io_files is None:
        print(f"no file found in {input_file_or_folder} ... no slicer scene")
        return []
    region_dirs = []
    if model_type in ('subregion', 'cascade_subregion'):
        pred_dir = os.path.dirname(io_files.output_files[0])
        # only the region models of this prediction (same selection as regroup_regions)
        expected = _get_region_names(folder_with_parameter_files[1])[1]
        region_dirs = [join(pred_dir, d) for d in expected if os.path.isdir(join(pred_dir, d))]
    return write_scenes(io_files.input_files, io_files.output_files, region_dirs)


def _tissue_to_first_final_label(dfv):
    """
    tissue name -> first (lowest, non background) final label of this region, from the All_lab csv
    The region grouping columns are searched in order (first one containing the name wins).
    """
    dic = {}
    for col in ['targetReg_Name', 'tissueRegion_Name', 'tissueSynth_Name', 'Stratified_Tissue_Region', 'Name']:
        dfc = dfv[dfv.label > 0]
        for name, val in dfc.groupby(col).label.min().items():
            dic.setdefault(name, int(val))
    return dic


def _check_regroup_regions(folder_with_parameter_files):
    """--regroup_regions : ValueError if the 2 GM parcellations (GM_AssN and GM_allen) are selected"""
    if _get_model_type(folder_with_parameter_files) in ('subregion', 'cascade_subregion'):
        check_one_gm(_get_region_names(folder_with_parameter_files[1])[1])


def regroup_regions(
        input_file_or_folder: str,
        output_file_or_folder: str,
        num_model: int = 1,
        regions='all',
        lowres: bool = False,
):
    """
    lowres : (model 4) the region models of --lowres (1mm version of a region when available)
    Merge the tissue prediction and the sub-region predictions into one label map
    (All_lab_AssN_*, labels of All_lab_AssN_remaps.csv), plus the lobe maps.
    Only one GM parcellation can be regrouped : ValueError if GM_AssN and GM_allen are both selected (default -r all).
    With GM_allen : All_lab_Allen_*, labels of All_lab_Allen_remaps.csv (same order as the AssN table,
    the AssN GM 39-138 replaced by the allen GM 39-144, the next labels shifted by +6), otherwise All_lab_AssN_*.
    The fixed values below are those of the AssN table (with the GM_allen table : +6 from Thal).
    Tissues without sub-region prediction (region not selected with --region, or not predicted) keep
    their tissue extent and are set to the first final label of their region (fixed values) :
        CSF 1, WM 3, Cereb 5, Head 11, GM 39, Thal 239, deep_nuclei 273, Skull 329, Lesion 353
    """
    # download=False : only the output prefix and the model type are needed
    folder_with_parameter_files, existing_fold, out_prefix = get_model_path_and_fold(num_model, regions,
                                                                                     lowres=lowres, download=False)

    model_type = _get_model_type(folder_with_parameter_files)
    print(f" model {num_model} type: {model_type})")
    _check_regroup_regions(folder_with_parameter_files)
    pred_dir, out_prefix = _resolve_output_dir(input_file_or_folder, output_file_or_folder, out_prefix,
                                               LOWRES_SUFFIX if lowres else '')

    # regex anchored with ^ : high res outputs (r05_pred_...) must not be matched
    if os.path.isfile(input_file_or_folder):
        input_name = get_parent_path(input_file_or_folder)[1]
        pred_regex = f'^{out_prefix}.*{input_name}'
    else:
        pred_regex = f'^{out_prefix}.*nii'

    def _our_preds(folder):
        # same output folder (absolute -o) : the --lowres outputs (<prefix>_res1mm_*) are not ours
        fp = gfile(folder, pred_regex)
        return fp if lowres else [f for f in fp if not os.path.basename(f).startswith(out_prefix + LOWRES_SUFFIX)]

    fpreds = _our_preds(pred_dir)

    # region output folders (Lesion excluded : its prediction is not regrouped, as before)
    dreg = [d for d in gdir(pred_dir, '^(pred_reg_|reg_)') if os.path.basename(d) != 'reg_Lesion']
    if model_type in ('subregion', 'cascade_subregion'):
        # only the outputs of the region models of this prediction : a region can exist at 2 resolutions
        # (ex CSF P2 default, CSF P4 --lowres) : same folder reg_CSF, files told apart by their prefix (_our_preds)
        expected = set(_get_region_names(folder_with_parameter_files[1])[1])
        ignored = [d for d in dreg if os.path.basename(d) not in expected]
        if ignored:
            print(f'ignoring region outputs of other models : {[os.path.basename(d) for d in ignored]}')
        dreg = [d for d in dreg if os.path.basename(d) in expected]
    for region_dir in dreg:
        if not (len(_our_preds(region_dir)) == len(fpreds)):
            raise FileNotFoundError(f"missing prediction in {region_dir}")

    print(f'found  {len(fpreds)} predictions and {len(dreg)} region (all predicted)')

    region_dir = [os.path.basename(d) for d in dreg]
    region = [region_of_dir(d) for d in region_dir]
    dir_code = join(get_parent_path(os.path.realpath(__file__))[0], 'labels')  # label tables (csv)
    dfv = pd.read_csv(join(dir_code, ALL_LAB_TABLE + '.csv'))
    # labels of All_lab_* : GM of GM_allen if it is the GM model regrouped, otherwise GM of AssN
    all_lab_csv = all_lab_table(region_dir)
    dfall = dfv if all_lab_csv == ALL_LAB_TABLE else pd.read_csv(join(dir_code, all_lab_csv + '.csv'))
    print(f'All_lab labels from {all_lab_csv}.csv')
    dicNv = {dfs.Name: dfs.label for _, dfs in dfall.iterrows()}
    # lobes (GM labels) : Lobes_Name column of the table (same lobe values in both tables)
    dicNRegLobe = {dfs.Name: dfs.Lobes_Name for _, dfs in dfall.iterrows() if not pd.isna(dfs.Lobes)}
    dicVasLobe_name2val = {dfs.Lobes_Name: dfs.Lobes for _, dfs in dfv.iterrows() if not pd.isna(dfs.Lobes)}
    dicTissue2first = _tissue_to_first_final_label(dfall)

    def _remap(fpred_file, dic_remap, ft):
        # remap of a region prediction, resampled to the tissue prediction grid if needed
        ilr = tio.LabelMap(fpred_file)
        ilr.data = ilr.data.to(torch.int16)  # WM labels above 256 : needed for the remap
        tmap = tio.RemapLabels(dic_remap)
        if ilr.shape != il.shape:
            ilr = tio.Resample(target=ft)(ilr)
        return tmap(ilr)

    for ft in fpreds:
        fn = f'{out_prefix}' + get_parent_path(ft)[1][len(out_prefix):]
        # name of the merged outputs : 'pred_' is dropped (older prefixes), other prefixes (siamV03_ ...) are kept
        fn_out = fn.removeprefix('pred_')
        fo_all = os.path.join(pred_dir, all_lab_prefix(region_dir) + fn_out)
        if os.path.isfile(fo_all):
            print(f'skiping existing out {fo_all}')
            continue

        dic_lab_tissue = _load_tissue_labels(pred_dir + '/toto')
        il = tio.LabelMap(ft)
        dataremap = torch.zeros_like(il.data.to(torch.int16))

        for regn, regd in zip(region, region_dir):
            fpred = gfile(os.path.join(pred_dir, regd), '^' + fn)
            if not len(fpred) == 1:
                raise FileNotFoundError(f'missing prediction {fn} in {os.path.join(pred_dir, regd)}')
            dicreg = _load_tissue_labels(fpred)
            ilreg = _remap(fpred[0], {v: dicNv[k] for k, v in dicreg.items()}, ft)
            dataremap += ilreg.data.to(torch.int16)
            dic_lab_tissue.pop(regn, None)
            if regn == 'GM':  # lobe map
                fo = os.path.join(pred_dir, ('Lobes_GMAllen_' if 'allen' in regd.lower() else 'Lobes_GMAssN_') + fn_out)
                if not os.path.isfile(fo):
                    _remap(fpred[0], {v: dicVasLobe_name2val[dicNRegLobe[k]] for k, v in dicreg.items()}, ft).save(fo)
                    print(f"saving{fo}")

        dic_lab_tissue.pop('background', None)
        if len(dic_lab_tissue) == 0:
            print('all region added')
        else:
            # tissues without sub-region prediction : their tissue label (ex GM=1) would collide with
            # the final labels (1 = R_CSF), so they are mapped to the first final label of the region
            for tissue_name, tissue_val in dic_lab_tissue.items():
                final_val = dicTissue2first.get(tissue_name)
                if final_val is None or not isinstance(tissue_val, int):
                    print(f'WARNING no final label found for tissue {tissue_name}, set to 0')
                    continue
                print(f'no sub-region for {tissue_name}: tissue label {tissue_val} -> {final_val}')
                dataremap[(il.data == tissue_val) & (dataremap == 0)] = final_val

        ilall = tio.LabelMap(tensor=dataremap, affine=il.affine)
        ilall.save(fo_all)
        print(f"saving{fo_all}")
