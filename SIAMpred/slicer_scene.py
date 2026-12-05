"""3D Slicer scenes (.mrml) of the SIAM predictions (option --slicer_scene).

One scene per input file, in the sub-folder 'slicer_scene' of the output folder :
    slicer_scene/<prediction name>.mrml  : input image + label maps, each with its color table
    slicer_scene/*.ctbl                  : the color tables used by the scenes
The scene refers to the nifti files with paths relative to the scene folder (no copy of the images) : keep the
output folder structure (and the input image location) when moving the results.

With All_lab_* (--regroup_regions), the regions are also added as 3D segmentations (slicer_scene/<name>_seg/*.seg.nrrd,
one per region, the GM split per lobe), in folders of the Data module : <subject> > Regions > GM > GM_frontal ...
(the eye of a folder shows / hides all its content), GM visible at start, outlines in the slice views.

Label maps of a scene (when they exist) :
    - the regrouped map All_lab_* (--regroup_regions, shown at start when there is no segmentation),
      color table vascular_All_label_remaps.ctbl
    - the lobe maps Lobes_GMAllen_* / Lobes_GMAssN_*, color table vascular_Lobes.ctbl
    - the tissue prediction (shown when there is no All_lab_*), color table from its dataset.json
    - the sub-region predictions pred_reg_*/, color tables from their dataset.json
The colors come from the .ctbl files shipped in SIAMpred/ (generated from the label csv files by
scripts/make_slicer_ctbl.py), looked up by label name.
"""
import hashlib
import json
import os
import shutil
from xml.sax.saxutils import quoteattr

CODE_DIR = os.path.dirname(os.path.realpath(__file__))
SCENE_DIR_NAME = 'slicer_scene'
CTBL_ALL_LAB = 'vascular_All_label_remaps.ctbl'
CTBL_LOBES = 'vascular_Lobes.ctbl'
CTBL_TISSUE = 'tissue_V04.ctbl'
# name -> color lookup order (first file containing the name wins)
CTBL_NAME_SOURCES = (CTBL_TISSUE, CTBL_ALL_LAB, 'allen_All_label_remaps.ctbl', CTBL_LOBES)
LESION_COLOR = (255, 0, 0)


# ============================================================================
# Color tables
# ============================================================================
def read_ctbl(path):
    """Slicer color table -> list of (value, name, (R, G, B, A))"""
    entries = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith('#'):
                continue
            entries.append((int(parts[0]), parts[1], tuple(int(c) for c in parts[2:6])))
    return entries


def write_ctbl(entries, path):
    """entries : list of (value, name, (R, G, B, A)), names without spaces"""
    with open(path, 'w') as f:
        for value, name, rgba in sorted(entries, key=lambda e: e[0]):
            f.write(f"{int(value)} {str(name).replace(' ', '_')} {' '.join(str(int(c)) for c in rgba)}\n")


def name_colors():
    """label name -> (R, G, B, A), from the .ctbl files of the code (CTBL_NAME_SOURCES order)"""
    dic = {}
    for fname in CTBL_NAME_SOURCES:
        fpath = os.path.join(CODE_DIR, fname)
        if os.path.isfile(fpath):
            for _, name, rgba in read_ctbl(fpath):
                dic.setdefault(name, rgba)
    return dic


def _fallback_color(name):
    """unknown label name : red for lesions, otherwise a fixed color drawn from the name"""
    if 'lesion' in name.lower():
        return LESION_COLOR + (255,)
    h = hashlib.md5(name.encode()).digest()
    return (64 + h[0] % 192, 64 + h[1] % 192, 64 + h[2] % 192, 255)


def ctbl_from_labels(labels, path, colors=None):
    """Write the color table of a label map from its dataset.json labels {name: value}"""
    colors = name_colors() if colors is None else colors
    entries = []
    for name, value in labels.items():
        if not isinstance(value, int):  # nnUNet region based labels (list of values) : not a label value
            continue
        name = str(name).replace(' ', '_')
        if value == 0:
            entries.append((0, name, (0, 0, 0, 0)))
        else:
            entries.append((value, name, colors.get(name) or _fallback_color(name)))
    write_ctbl(entries, path)


def _dataset_labels(folder):
    fjson = os.path.join(folder, 'dataset.json')
    if not os.path.isfile(fjson):
        return None
    with open(fjson) as f:
        return json.load(f).get('labels')


# ============================================================================
# MRML scene
# ============================================================================
def _ref(**roles):
    return ''.join(f'{role}:{node_id};' for role, node_id in roles.items() if node_id)


def write_mrml(scene_path, image_file, labelmaps, shown=0, label_opacity=0.6, segmentations=(), subject=None):
    """
    scene_path    : .mrml file written
    image_file    : background (scalar) volume
    labelmaps     : list of (nifti file, node name, color table file .ctbl)
    shown         : index (in labelmaps) of the label map displayed in the slice views (None : no label map shown)
    segmentations : list of (.seg.nrrd file, node name, folder path (tuple of folder names), visible) : shown in 3D
                    (closed surface computed at loading) and as outlines in the slice views, placed in folders
                    of the subject hierarchy (Data module : the eye of a folder shows / hides all its content)
    subject       : name of the top folder of the subject hierarchy (default : scene file name)
    File paths are written relative to the scene folder.
    """
    scene_dir = os.path.dirname(os.path.abspath(scene_path))

    def rel(f):
        return os.path.relpath(os.path.abspath(f), scene_dir)

    def name_of(f):
        base = os.path.basename(f)
        for ext in ('.nii.gz', '.nii', '.ctbl'):
            if base.endswith(ext):
                return base[:-len(ext)]
        return base

    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<MRML version="Slicer4.4.0" userTags="">']

    def node(tag, **atts):
        lines.append(f' <{tag} ' + ' '.join(f'{k}={quoteattr(str(v))}' for k, v in atts.items()) + ' />')

    # color tables (one node per distinct file)
    ctbl_ids = {}
    for _, _, ctbl in labelmaps:
        if ctbl and ctbl not in ctbl_ids:
            k = len(ctbl_ids) + 1
            ctbl_ids[ctbl] = f'vtkMRMLColorTableNode{k}'
            node('ColorTableStorage', id=f'vtkMRMLColorTableStorageNode{k}', name=f'ColorTableStorage{k}',
                 fileName=rel(ctbl))
            node('ColorTable', id=ctbl_ids[ctbl], name=name_of(ctbl), type='14',  # 14 : File
                 references=_ref(storage=f'vtkMRMLColorTableStorageNode{k}'))

    # input image
    node('VolumeArchetypeStorage', id='vtkMRMLVolumeArchetypeStorageNode1', name='VolumeArchetypeStorage1',
         fileName=rel(image_file), useCompression='1')
    node('VolumeDisplay', id='vtkMRMLScalarVolumeDisplayNode1', name='VolumeDisplay1',
         colorNodeID='vtkMRMLColorTableNodeGrey', autoWindowLevel='1', interpolate='1')
    node('Volume', id='vtkMRMLScalarVolumeNode1', name=name_of(image_file),
         references=_ref(display='vtkMRMLScalarVolumeDisplayNode1', storage='vtkMRMLVolumeArchetypeStorageNode1'))

    # label maps
    label_ids = []
    for k, (fnii, nname, ctbl) in enumerate(labelmaps, start=1):
        sid, did, vid = (f'vtkMRMLVolumeArchetypeStorageNode{k + 1}', f'vtkMRMLLabelMapVolumeDisplayNode{k}',
                         f'vtkMRMLLabelMapVolumeNode{k}')
        node('VolumeArchetypeStorage', id=sid, name=f'VolumeArchetypeStorage{k + 1}', fileName=rel(fnii),
             useCompression='1')
        node('LabelMapVolumeDisplay', id=did, name=f'LabelMapVolumeDisplay{k}',
             colorNodeID=ctbl_ids.get(ctbl, 'vtkMRMLColorTableNodeLabels'))
        node('LabelMapVolume', id=vid, name=nname or name_of(fnii), references=_ref(display=did, storage=sid))
        label_ids.append(vid)

    # segmentations (3D)
    seg_ids = []
    for k, (fseg, nname, _, visible) in enumerate(segmentations, start=1):
        sid, did, nid = (f'vtkMRMLSegmentationStorageNode{k}', f'vtkMRMLSegmentationDisplayNode{k}',
                         f'vtkMRMLSegmentationNode{k}')
        vis = 'true' if visible else 'false'
        node('SegmentationStorage', id=sid, name=f'SegmentationStorage{k}', fileName=rel(fseg), useCompression='1')
        node('SegmentationDisplay', id=did, name=f'SegmentationDisplay{k}', visibility=vis, visibility2D='true',
             visibility3D='true', PreferredDisplayRepresentationName2D='Binary labelmap',
             PreferredDisplayRepresentationName3D='Closed surface', Visibility2DFill='false',
             Visibility2DOutline='true', Opacity3D='1')
        node('Segmentation', id=nid, name=nname, references=_ref(display=did, storage=sid))
        seg_ids.append(nid)

    # slice views : input image in background, the shown label map on top
    label_id = label_ids[shown] if (shown is not None and label_ids) else None
    node('Selection', id='vtkMRMLSelectionNodeSingleton', name='Selection', singletonTag='Singleton',
         references=_ref(activeVolume='vtkMRMLScalarVolumeNode1', activeLabelVolume=label_id))
    for view in ('Red', 'Yellow', 'Green'):
        node('SliceComposite', id=f'vtkMRMLSliceCompositeNode{view}', name=f'SliceComposite{view}',
             layoutName=view, labelOpacity=f'{label_opacity:g}',
             references=_ref(backgroundVolume='vtkMRMLScalarVolumeNode1', labelVolume=label_id))
    if segmentations:  # 3D view + 3 slices
        node('Layout', id='vtkMRMLLayoutNodevtkMRMLLayoutNode', name='Layout', singletonTag='vtkMRMLLayoutNode',
             currentViewArrangement='1')

    # subject hierarchy : subject folder > volumes, label maps, segmentation folders
    # (items are resolved by Slicer at import, parent ids refer to the ids of this file)
    items = []  # (id, parent, xml attributes)
    folder_ids = {}

    def item(parent, **atts):
        items.append((len(items) + 1, parent, atts))
        return len(items)

    scene_item = item(0, name='Scene', type='', attributes='Level^Scene|')
    subject_item = item(scene_item, name=subject or name_of(scene_path).removesuffix('.mrml'), type='Folder',
                        attributes='Level^Folder|')
    item(subject_item, dataNode='vtkMRMLScalarVolumeNode1', type='Volumes')
    for vid in label_ids:
        item(subject_item, dataNode=vid, type='LabelMaps')
    for nid, (_, _, folders, _) in zip(seg_ids, segmentations):
        parent = subject_item
        for depth in range(len(folders)):
            key = tuple(folders[:depth + 1])
            if key not in folder_ids:
                # folder display node : the folder visibility (eye in the Data module, or
                # shNode.SetItemDisplayVisibility) applies to all the content of the folder
                fid = f'vtkMRMLFolderDisplayNode{len(folder_ids) + 1}'
                node('FolderDisplay', id=fid, name=key[-1], hideFromEditors='false', visibility='true')
                folder_ids[key] = item(parent, dataNode=fid, type='Folder', attributes='Level^Folder|')
            parent = folder_ids[key]
        item(parent, dataNode=nid, type='Segmentations')
    lines.append(' <SubjectHierarchy id="vtkMRMLSubjectHierarchyNode1" name="SubjectHierarchy" '
                 'attributes="SubjectHierarchyVersion:2">')
    for iid, parent, atts in items:
        expanded = 'true' if iid <= subject_item or atts.get('type') == 'Folder' else 'false'  # segmentations folded
        extra = ' '.join(f'{k}={quoteattr(str(v))}' for k, v in atts.items())
        lines.append(f'  <SubjectHierarchyItem id="{iid}" {extra} parent="{parent}" expanded="{expanded}">'
                     '</SubjectHierarchyItem>')
    lines.append(' </SubjectHierarchy>')
    lines.append('</MRML>')

    with open(scene_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ============================================================================
# Segmentations (.seg.nrrd)
# ============================================================================
def write_seg_nrrd(path, data, affine, segments):
    """
    Slicer segmentation file (binary labelmap, one layer) from a label array.
    data     : 3D integer array (voxel order of the nifti), only the values of segments are kept
    affine   : nifti affine (voxel -> RAS)
    segments : list of (label value, name, (R, G, B) 0-255)
    The volume is cropped to the bounding box of the segments. Return False if no segment voxel.
    """
    import gzip
    import numpy as np
    values = [v for v, _, _ in segments]
    mask = np.isin(data, values)
    if not mask.any():
        return False
    idx = np.nonzero(mask)
    lo = [int(i.min()) for i in idx]
    hi = [int(i.max()) + 1 for i in idx]
    crop = np.where(mask, data, 0)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    crop = crop.astype(np.int16 if crop.max() < 32768 else np.int32)
    ras2lps = np.diag([-1, -1, 1])
    directions = ras2lps @ affine[:3, :3]
    origin = ras2lps @ (affine[:3, :3] @ np.array(lo) + affine[:3, 3])
    size = crop.shape
    extent = f'0 {size[0] - 1} 0 {size[1] - 1} 0 {size[2] - 1}'

    def vec(v):
        return '(' + ','.join(f'{x:.10g}' for x in v) + ')'

    header = ['NRRD0004', f"type: {'short' if crop.dtype == np.int16 else 'int'}", 'dimension: 3',
              'space: left-posterior-superior', f'sizes: {size[0]} {size[1]} {size[2]}',
              'space directions: ' + ' '.join(vec(directions[:, i]) for i in range(3)),
              'kinds: domain domain domain', 'endian: little', 'encoding: gzip', f'space origin: {vec(origin)}',
              'Segmentation_ContainedRepresentationNames:=Binary labelmap|Closed surface|',
              'Segmentation_ConversionParameters:=Smoothing factor|0.5|&',
              'Segmentation_MasterRepresentation:=Binary labelmap',
              'Segmentation_ReferenceImageExtentOffset:=0 0 0']
    for i, (value, name, rgb) in enumerate(segments):
        header += [f'Segment{i}_ID:=Segment_{value}', f'Segment{i}_Name:={name}',
                   f"Segment{i}_Color:={' '.join(f'{c / 255:.6g}' for c in rgb[:3])}",
                   f'Segment{i}_LabelValue:={value}', f'Segment{i}_Layer:=0', f'Segment{i}_Extent:={extent}',
                   f'Segment{i}_NameAutoGenerated:=0', f'Segment{i}_ColorAutoGenerated:=0']
    with open(path, 'wb') as f:
        f.write(('\n'.join(header) + '\n\n').encode())
        f.write(gzip.compress(crop.astype(crop.dtype.newbyteorder('<')).tobytes(order='F')))
    return True


def region_hierarchy(csv_file=None):
    """
    label -> (folder path, segmentation name) from the vascular_All csv (labels of All_lab_*) :
    one segmentation per region (targetReg_Name), the GM split in one segmentation per lobe (Lobes_Name)
        GM          -> ('GM',), 'GM_frontal' ...  (GM_hippo, GM_Amyg, GM_other)
        other region -> (), 'WM' ...
    """
    import pandas as pd
    df = pd.read_csv(csv_file or os.path.join(CODE_DIR, 'vascular_All_label_remaps.csv'))
    hier = {}
    for _, row in df[df.label > 0].iterrows():
        region = row.targetReg_Name
        if region == 'GM':
            lobe = row.Lobes_Name if isinstance(row.Lobes_Name, str) and row.Lobes_Name != 'background' else 'X_other'
            hier[int(row.label)] = (('GM',), 'GM_' + lobe.split('_', 1)[1])
        else:
            hier[int(row.label)] = ((), region)
    return hier


def write_region_segmentations(fall, out_dir, prefix, colors=None, visible_folders=('GM',)):
    """
    Segmentations of the regrouped map All_lab_* (one .seg.nrrd per region / GM lobe), in out_dir.
    Return the list of (file, node name, folder path, visible) for write_mrml.
    """
    import nibabel as nib
    import numpy as np
    colors = name_colors() if colors is None else colors
    names = {v: n for v, n, _ in read_ctbl(os.path.join(CODE_DIR, CTBL_ALL_LAB))}
    hier = region_hierarchy()
    img = nib.load(fall)
    data = np.asarray(img.dataobj)
    present = set(np.unique(data).tolist()) - {0}
    groups = {}
    for value in sorted(present):
        if value not in hier:
            print(f'WARNING label {value} of {os.path.basename(fall)} not in the label table')
            continue
        folders, sname = hier[value]
        name = names.get(value, str(value))
        groups.setdefault((folders, sname), []).append((value, name, colors.get(name) or _fallback_color(name)))
    segs = []
    for (folders, sname), segments in groups.items():
        fseg = os.path.join(out_dir, f'{prefix}{sname}.seg.nrrd')
        if write_seg_nrrd(fseg, data, img.affine, segments):
            visible = bool(folders) and folders[0] in visible_folders or sname in visible_folders
            segs.append((fseg, sname, ('Regions',) + folders, visible))
    order = {'GM': 0, 'WM': 1, 'deep_nuclei': 2, 'Thal': 3, 'Cereb': 4, 'CSF': 5, 'Lesion': 6, 'Skull': 7, 'Head': 8}
    segs.sort(key=lambda s: (order.get(s[1].split('_')[0] if s[1].startswith('GM_') else s[1], 9), s[1]))
    return segs


# ============================================================================
# Scenes of a prediction
# ============================================================================
def _nii(f):
    for ext in ('.nii.gz', '.nii'):
        if os.path.isfile(f + ext):
            return f + ext
    return None


def write_scenes(input_files, output_files, region_dirs=(), scene_dir=None, segmentations=True):
    """
    segmentations : with All_lab_* (--regroup_regions), add the 3D segmentations of the regions (one .seg.nrrd per
                    region, GM split per lobe), in folders (Regions > GM > GM_frontal ...)
    input_files  : input images
    output_files : tissue predictions (same order), WITHOUT extension
    region_dirs  : sub-region output folders (pred_reg_*) to add to the scenes
    scene_dir    : default <output folder>/slicer_scene
    Return the list of the written scenes
    """
    if not output_files:
        return []
    pred_dir = os.path.dirname(output_files[0])
    scene_dir = scene_dir or os.path.join(pred_dir, SCENE_DIR_NAME)
    os.makedirs(scene_dir, exist_ok=True)
    colors = name_colors()

    # color tables : the shipped ones (All_lab, lobes) copied, the others generated from the dataset.json labels
    ctbl_all, ctbl_lobes = os.path.join(scene_dir, CTBL_ALL_LAB), os.path.join(scene_dir, CTBL_LOBES)
    for src, dst in ((CTBL_ALL_LAB, ctbl_all), (CTBL_LOBES, ctbl_lobes)):
        shutil.copyfile(os.path.join(CODE_DIR, src), dst)

    ctbl_tissue = os.path.join(scene_dir, 'tissue.ctbl')
    labels = _dataset_labels(pred_dir)
    if labels:
        ctbl_from_labels(labels, ctbl_tissue, colors)
    else:
        print(f'WARNING no dataset.json in {pred_dir}, model 4 tissue colors used for the tissue prediction')
        shutil.copyfile(os.path.join(CODE_DIR, CTBL_TISSUE), ctbl_tissue)

    region_ctbl = {}
    for rdir in region_dirs:
        labels = _dataset_labels(rdir)
        rname = os.path.basename(os.path.normpath(rdir))
        if labels:
            region_ctbl[rdir] = os.path.join(scene_dir, rname + '.ctbl')
            ctbl_from_labels(labels, region_ctbl[rdir], colors)
        else:
            print(f'WARNING no dataset.json in {rdir}, default label colors for {rname}')
            region_ctbl[rdir] = None

    scenes = []
    for fin, fout in zip(input_files, output_files):
        ftissue = _nii(fout)
        if ftissue is None:
            print(f'WARNING missing prediction {fout}.nii.gz : no slicer scene')
            continue
        name = os.path.basename(fout)
        name_out = name.removeprefix('pred_')  # same naming as regroup_regions
        labelmaps = []
        fall = _nii(os.path.join(pred_dir, 'All_lab_' + name_out))
        if fall:
            labelmaps.append((fall, 'All_lab', ctbl_all))
        for lobe in ('Lobes_GMAllen_', 'Lobes_GMAssN_'):
            flobe = _nii(os.path.join(pred_dir, lobe + name_out))
            if flobe:
                labelmaps.append((flobe, lobe.rstrip('_'), ctbl_lobes))
        shown = 0 if fall else len(labelmaps)
        labelmaps.append((ftissue, 'tissue', ctbl_tissue))
        for rdir in region_dirs:
            freg = _nii(os.path.join(rdir, name))
            if freg:
                rname = os.path.basename(os.path.normpath(rdir)).removeprefix('pred_')
                labelmaps.append((freg, rname, region_ctbl[rdir]))

        segs = []
        if segmentations and fall:
            seg_dir = os.path.join(scene_dir, name + '_seg')
            os.makedirs(seg_dir, exist_ok=True)
            segs = write_region_segmentations(fall, seg_dir, '', colors)
            if segs:  # region outlines in the slice views : the All_lab label map is not shown at start (1 click away)
                shown = None
        scene = os.path.join(scene_dir, name + '.mrml')
        write_mrml(scene, fin, labelmaps, shown=shown, segmentations=segs, subject=name)
        print(f'saving {scene}')
        scenes.append(scene)
    return scenes
