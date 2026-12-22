"""Streaming inference of nnUNetPredictorSIAM (nnU-Net >= 2.9) : same labels as the default inference, on the input grid and
at the model resolution (--HR). Preprocessing of the fast mode : the head only, same values as the whole image.
No model nor data needed (small random networks, on the cpu) : python -m pytest tests"""
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from scipy import ndimage as ndi

from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.utilities.label_handling.label_handling import LabelManager, convert_labelmap_to_one_hot
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
import SIAMpred.nn_prediction as nnp
from SIAMpred.nn_prediction import ConfigurationManagerSIAM, PreprocessorSIAM, nnUNetPredictorSIAM

if nnp.nnUNetPredictorStreaming is None:
    pytest.skip('nnU-Net without streaming inference', allow_module_level=True)
from nnunetv2.preprocessing.preprocessors.default_preprocessor import skip_seg_kwargs  # nnU-Net >= 2.9

ORDERS = [([0, 1, 2], [0, 1, 2]), ([1, 2, 0], [2, 0, 1])]  # transpose_forward, transpose_backward
RESAMPLING = {'order': 1, 'order_z': 0, 'force_separate_z': None}  # plans of model 4


def _small_net(num_classes, seed, num_inputs=1):
    """a UNet as those of nnU-Net, which only detaches the output layer of these ones (to keep the features)"""
    torch.manual_seed(seed)
    net = PlainConvUNet(num_inputs, 2, [4, 8], torch.nn.Conv3d, 3, [1, 2], 1, num_classes, 1, conv_bias=True,
                        norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs={'affine': True}, nonlin=torch.nn.LeakyReLU)
    with torch.no_grad():
        net.decoder.seg_layers[-1].weight.mul_(6)
    return net.eval()


def _managers(spacing, order=ORDERS[0], fast=False, previous_stage=None):
    kwargs = {f'resampling_fn_{k}_kwargs': dict(RESAMPLING, is_seg=k == 'seg', order=3 if k == 'data' else 1)
              for k in ('data', 'seg', 'probabilities')}
    conf = ConfigurationManagerSIAM({
        'architecture': {}, 'previous_stage': previous_stage, 'patch_size': [16, 16, 16], 'spacing': list(spacing),
        'preprocessor_name': 'DefaultPreprocessor', 'normalization_schemes': ['ZScoreNormalization'],
        'use_mask_for_norm': [False], **kwargs,
        **{f'resampling_fn_{k}': 'resample_data_or_seg_to_shape' for k in ('data', 'seg', 'probabilities')}})
    plans = PlansManager({'transpose_forward': order[0], 'transpose_backward': order[1], 'siam_fast': fast,
                          'foreground_intensity_properties_per_channel': {'0': {}}})
    return plans, conf


def _predictor(num_classes, folds, spacing, order, cascade=False):
    predictor = nnUNetPredictorSIAM(device=torch.device('cpu'), use_mirroring=False, allow_tqdm=False, quiet=True)
    nets = [_small_net(num_classes, seed, num_classes if cascade else 1) for seed in range(folds)]
    predictor.network = nets[0]
    predictor.list_of_parameters = [{k: v.clone() for k, v in net.state_dict().items()} for net in nets]
    predictor.plans_manager, predictor.configuration_manager = _managers(
        spacing, order, previous_stage='3d_lowres' if cascade else None)
    labels = {'background': 0, **{f'l{i}': i for i in range(1, num_classes)}}
    predictor.dataset_json = {'channel_names': {'0': 'T1'}, 'labels': labels, 'file_ending': '.nii.gz'}
    predictor.label_manager = LabelManager(labels, None)
    return predictor


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('num_classes,folds', [(4, 2), (13, 2)])  # nnU-Net keeps the logits / the features
@pytest.mark.parametrize('no_background', [False, True])
@pytest.mark.parametrize('model_shape,input_shape,input_spacing', [
    ((40, 36, 32), (20, 18, 16), (1., 1., 1.)),
    ((40, 36, 32), (29, 26, 23), (.7, .7, .7)),
    ((40, 36, 32), (40, 36, 32), (.5, .5, .5)),
    ((40, 36, 32), (4, 26, 23), (5., .7, .7)),  # thick slices : separate resampling of the first axis
])
def test_same_labels_as_default(order, num_classes, folds, no_background, model_shape, input_shape, input_spacing):
    predictor = _predictor(num_classes, folds, [.5] * 3, order)
    predictor.force_no_background = no_background
    low = torch.randn((1, 1, 8, 8, 8), generator=torch.Generator().manual_seed(1))
    data = F.interpolate(low, size=model_shape, mode='trilinear')[0]
    full = [n + 3 for n in input_shape]  # cropped by 1 voxel on one side, 2 on the other
    properties = dict(shape_after_cropping_and_before_resampling=input_shape, shape_before_cropping=full,
                      bbox_used_for_cropping=[[1, n + 1] for n in input_shape], siam_stuff={},
                      spacing=[input_spacing[i] for i in order[1]])  # given in the order of the image

    logits = predictor.predict_logits_from_preprocessed_data(data).numpy()
    expected = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits.copy(), predictor.plans_manager, predictor.configuration_manager, predictor.label_manager, properties)
    expected_highres = logits.argmax(0)

    predictor._prepare_standalone_inference()
    assert (predictor._detached_head is not None) == (num_classes == 13)
    seg, none = predictor._predict_case(data, properties, None, torch.half)
    predictor.plans_manager.plans['siam_highres_prefix'] = 'r05_'
    seg_hr_run, seg_highres = predictor._predict_case(data, properties, None, torch.half)
    with mock.patch.object(predictor, '_predict_and_export_streaming', side_effect=torch.cuda.OutOfMemoryError):
        seg_oom, seg_highres_oom = predictor._predict_case(data, properties, None, torch.half)

    assert none is None
    assert len(np.unique(expected)) > 2
    np.testing.assert_array_equal(seg_oom, expected)  # default inference
    np.testing.assert_array_equal(seg_highres_oom, expected_highres)
    for a, b in ((seg, expected), (seg_hr_run, expected), (seg_highres, expected_highres)):
        assert a.shape == b.shape
        assert np.mean(a != b) < 2e-3  # float16 rounding : other order of the sums
    if no_background:
        assert (seg_highres > 0).all()


@pytest.mark.parametrize('order', ORDERS)
def test_fast_mode_crops_to_the_head(order):
    rng = np.random.default_rng(0)
    shape = (60, 64, 56)
    image = ndi.gaussian_filter(rng.standard_normal(shape), 1.5).astype(np.float32)[None] * 100 + 300
    image[:, :3] = 0  # empty border, left out of the normalization by nnU-Net
    head = np.zeros((1, *shape), np.float32)
    head[0, 20:40, 22:45, 18:30] = 1
    dataset = {'labels': {'background': 0, 'head': 1}}
    out = {}
    for fast in (False, True):
        plans, conf = _managers([.5] * 3, order, fast)
        assert conf.preprocessor_class is PreprocessorSIAM
        out[fast] = PreprocessorSIAM(verbose=False).run_case_npy(image, head, {'spacing': [1.] * 3}, plans, conf, dataset)
    (data, seg, prop), (data_fast, seg_fast, prop_fast) = out[False], out[True]
    box = [[20 - 10, 40 + 10], [22 - 10, 45 + 10], [18 - 10, 30 + 10]]  # margin of 10 mm
    assert prop_fast['bbox_used_for_cropping'] == [box[i] for i in order[0]]
    assert tuple(prop_fast['shape_before_cropping']) == tuple(prop['shape_before_cropping'])
    start = [lo for lo, _ in prop['bbox_used_for_cropping']]
    crop = tuple(slice(2 * (box[i][0] - s), 2 * (box[i][1] - s)) for i, s in zip(order[0], start))
    np.testing.assert_array_equal(np.maximum(seg_fast[0], 0), np.maximum(seg[0][crop], 0))
    inside = (0, *[slice(12, -12)] * 3)  # away from the border of the crop, where the splines differ
    np.testing.assert_allclose(data_fast[0][inside[1:]], data[0][crop][inside[1:]], atol=1e-3)


@pytest.mark.parametrize('fast', [False, True])
def test_other_grid_than_the_previous_stage(fast):
    """ex : output of the first stage of a previous run, for an input replaced since"""
    plans, conf = _managers([.5] * 3, fast=fast)
    image, labels = np.ones((1, 20, 18, 16), np.float32), np.ones((1, 16, 18, 16), np.float32)
    with pytest.raises(AssertionError):
        PreprocessorSIAM(verbose=False).run_case_npy(image, labels, {'spacing': [1.] * 3}, plans, conf, {'labels': {}})


def test_no_nonzero_mask_without_previous_stage():
    """nnU-Net looks for return_seg in the signature, to leave out the mask that is not used"""
    assert skip_seg_kwargs(PreprocessorSIAM(verbose=False).run_case_npy) == {'return_seg': False}
    plans, conf = _managers([.5] * 3)
    image = np.random.default_rng(0).normal(size=(1, 20, 18, 16)).astype(np.float32)
    image[:, :3] = 0
    (a, mask, _), (b, none, _) = [PreprocessorSIAM(verbose=False).run_case_npy(
        image, None, {'spacing': [1.] * 3}, plans, conf, {'labels': {}}, return_seg=r) for r in (True, False)]
    assert mask is not None and none is None
    np.testing.assert_array_equal(a, b)


def test_previous_stage_labels_in_one_channel():
    predictor = _predictor(5, 2, (.5, .5, .5), ORDERS[0], cascade=True)
    rng = np.random.default_rng(0)
    image = rng.normal(size=(1, 24, 20, 12)).astype(np.float32)  # last axis smaller than the patch : padded
    labels = rng.integers(-1, 5, image.shape).astype(np.float32)  # -1 : outside of the nonzero part of the image
    one_hot = convert_labelmap_to_one_hot(labels[0], predictor.label_manager.foreground_labels, np.float32)
    preprocessed = mock.Mock(return_value=mock.Mock(run_case=mock.Mock(return_value=(image, labels, {}))))
    with mock.patch.object(ConfigurationManagerSIAM, 'preprocessor_class', preprocessed):
        data, _, _ = predictor._load_and_preprocess_single_case(
            None, (nnp.preprocess_fromfiles_save_to_queue, ([['image']], ['labels'], ['out'])))
    assert data.shape == (2, *image.shape[1:]) and data.dtype == np.float32
    out = [predictor.predict_logits_from_preprocessed_data(torch.from_numpy(d))
           for d in (data, np.vstack((image, one_hot)))]
    assert out[0].abs().max() > 0 and torch.equal(*out)


@pytest.mark.parametrize('previous', [None, [None]])  # nnU-Net gives a list of None without a previous stage
def test_single_case_without_previous_stage(previous):
    predictor = _predictor(3, 1, (1., 1., 1.), ORDERS[0])
    image = np.random.default_rng(0).normal(size=(1, 20, 18, 16)).astype(np.float32)
    run_case = mock.Mock(return_value=(image, np.zeros(image.shape, np.int8), {}))
    with mock.patch.object(ConfigurationManagerSIAM, 'preprocessor_class',
                           mock.Mock(return_value=mock.Mock(run_case=run_case))):
        data, _, _ = predictor._load_and_preprocess_single_case(
            None, (nnp.preprocess_fromfiles_save_to_queue, ([['image']], previous, ['out'])))
    np.testing.assert_array_equal(data, image)


@pytest.mark.parametrize('device,save_probabilities,streaming', [
    ('cpu', False, True), ('cuda', False, True), ('mps', False, False), ('cpu', True, False)])
def test_which_inference(device, save_probabilities, streaming):
    predictor = _predictor(3, 1, (1., 1., 1.), ORDERS[0])
    predictor.device = torch.device(device)
    case = nnp.preprocess_fromfiles_save_to_queue, ([['image']], None, ['out'])
    with mock.patch.object(nnp.nnUNetPredictor, 'predict_from_data_iterator') as default, \
            mock.patch.object(predictor, 'predict_single_case_streaming') as single, \
            mock.patch.object(predictor, '_ensure_weights'), \
            mock.patch.object(predictor, '_load_and_preprocess_single_case',
                              return_value=(np.zeros((1, 4, 4, 4), np.float32), {}, 0)):
        predictor.predict_from_data_iterator(case, save_probabilities)
    assert (single.call_count, default.call_count) == ((1, 0) if streaming else (0, 1))
    if not streaming:
        (item,), saved = default.call_args[0][:2]
        assert item['ofile'] == 'out' and item['data'].shape == (1, 4, 4, 4) and saved == save_probabilities


def test_next_model_after_a_detached_output_layer():
    predictor = _predictor(13, 2, (1., 1., 1.), ORDERS[0])
    predictor._prepare_standalone_inference()
    assert predictor._detached_head is not None
    with mock.patch.object(nnp, 'check_nnunet_can_load'), pytest.raises(FileNotFoundError):
        predictor.initialize_from_trained_model_folder('no_model', [0])
    assert predictor._detached_head is None


def test_no_random_init():
    kaiming = torch.nn.init.kaiming_uniform_
    with nnp._no_random_init():
        net = torch.nn.Conv3d(1, 4, 3)
        assert torch.nn.init.kaiming_uniform_ is not kaiming
    assert torch.nn.init.kaiming_uniform_ is kaiming
    reference = torch.nn.Conv3d(1, 4, 3)
    net.load_state_dict(reference.state_dict())
    assert torch.equal(net.weight, reference.weight) and torch.equal(net.bias, reference.bias)


def test_shared_weights_are_copied_once():
    a, b = torch.rand(4, 3), torch.rand(5)
    params = {'encoder.w': a, 'decoder.encoder.w': a, 'decoder.b': b, 'transposed': a.T, 'part': a[0]}
    with mock.patch.object(torch.Tensor, 'pin_memory', torch.Tensor.clone):  # no GPU needed
        out = nnp._pin_once(params)
    assert list(out) == list(params) and all(torch.equal(out[k], params[k]) for k in params)
    assert out['encoder.w'] is out['decoder.encoder.w']
    assert len({id(v) for v in out.values()}) == 4 and out['encoder.w'].data_ptr() != a.data_ptr()
