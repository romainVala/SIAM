"""Cubic resampling of the input image : ConfigurationManagerSIAM must give the values of nnU-Net's default resampling
(up to the float32 rounding), and use the default function for any setting without a fast equivalent.
No model nor data needed : python -m pytest tests"""
import pickle
from unittest import mock

import numpy as np
import pytest
from scipy import ndimage as ndi

from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager
import SIAMpred.nn_prediction as nnp
from SIAMpred.nn_prediction import ConfigurationManagerSIAM

MODEL4_DATA_KWARGS = {'is_seg': False, 'order': 3, 'order_z': 0, 'force_separate_z': None}  # plans of model 4


def _managers(data_kwargs=MODEL4_DATA_KWARGS):
    conf = {'architecture': {}, 'resampling_fn_data': 'resample_data_or_seg_to_shape',
            'resampling_fn_data_kwargs': dict(data_kwargs)}
    siam = ConfigurationManagerSIAM(dict(conf))
    siam = pickle.loads(pickle.dumps(siam))  # as sent to the nnU-Net workers
    return ConfigurationManager(dict(conf)), siam


def _image(shape, channels=1, seed=0):
    """smooth random image, z-scored as by nnU-Net before the resampling, with sharp edges (for the clipping)"""
    rng = np.random.default_rng(seed)
    x = ndi.gaussian_filter(rng.standard_normal((channels, *shape)), (0, 1.5, 1.5, 1.5))
    x[:, : shape[0] // 3] += 3  # step : overshoot of the cubic spline, clipped by skimage
    return ((x - x.mean()) / x.std()).astype(np.float32)


def _resample(manager, data, spacing_in, spacing_out):
    new_shape = [int(round(s * i / o)) for s, i, o in zip(data.shape[1:], spacing_in, spacing_out)]
    return manager.resampling_fn_data(data, new_shape, spacing_in, spacing_out)


@pytest.mark.parametrize('name,shape,channels,spacing_in,spacing_out', [
    ('1mm_to_05', (20, 18, 15), 1, [1.] * 3, [.5] * 3),
    ('07_to_05', (20, 18, 15), 1, [.7] * 3, [.5] * 3),
    ('08_to_1_down', (21, 18, 17), 1, [.8] * 3, [1.] * 3),
    ('per_axis_factors', (20, 18, 15), 1, [1., .7, .9], [.5] * 3),
    ('two_channels', (16, 14, 12), 2, [1.] * 3, [.5] * 3),
])
def test_fast_path_same_values(name, shape, channels, spacing_in, spacing_out):
    default, siam = _managers()
    data = _image(shape, channels)
    a = _resample(default, data, spacing_in, spacing_out)
    with mock.patch.object(nnp, '_cubic_matrix', wraps=nnp._cubic_matrix) as fast:
        b = _resample(siam, data, spacing_in, spacing_out)
    assert fast.called  # fast path taken
    assert b.dtype == a.dtype and b.shape == a.shape
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-6)
    for c in range(channels):  # clipped to the range of its own channel, as skimage
        assert data[c].min() <= b[c].min() and b[c].max() <= data[c].max()


@pytest.mark.parametrize('name,data_kwargs,spacing_in,dtype', [
    ('anisotropic_separate_z', MODEL4_DATA_KWARGS, [.7, .7, 4.9], np.float32),
    ('force_separate_z', dict(MODEL4_DATA_KWARGS, force_separate_z=True), [1., 1., 2.], np.float32),
    ('anisotropy_threshold_of_the_plans', dict(MODEL4_DATA_KWARGS, separate_z_anisotropy_threshold=1.5),
     [1., 1., 2.], np.float32),  # ratio 2 : separate z for these plans, not for the default threshold (3)
    ('order_1', dict(MODEL4_DATA_KWARGS, order=1), [1.] * 3, np.float32),
    ('float64_input', MODEL4_DATA_KWARGS, [1.] * 3, np.float64),
])
def test_other_settings_default_path(name, data_kwargs, spacing_in, dtype):
    default, siam = _managers(data_kwargs)
    data = _image((20, 18, 6), seed=1).astype(dtype)
    a = _resample(default, data, spacing_in, [.5] * 3)
    with mock.patch.object(nnp, '_cubic_matrix', wraps=nnp._cubic_matrix) as fast:
        b = _resample(siam, data, spacing_in, [.5] * 3)
    assert not fast.called
    np.testing.assert_array_equal(a, b)
