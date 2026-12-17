"""Resampling of the previous stage labels (cascade) : ConfigurationManagerSIAM must give exactly the labels of nnU-Net's
default resampling. No model nor data needed : python -m pytest tests"""
import pickle

import numpy as np
import pytest

from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager
from SIAMpred.nn_prediction import ConfigurationManagerSIAM, torch_seg_resampling_settles_ties

pytestmark = pytest.mark.skipif(not torch_seg_resampling_settles_ties(), reason='needs nnU-Net >= 2.9')

MODEL4_SEG_KWARGS = {'is_seg': True, 'order': 1, 'order_z': 0, 'force_separate_z': None}  # plans of model 4


def _managers(seg_kwargs=MODEL4_SEG_KWARGS):
    conf = {'architecture': {}, 'resampling_fn_seg': 'resample_data_or_seg_to_shape',
            'resampling_fn_seg_kwargs': dict(seg_kwargs)}
    siam = ConfigurationManagerSIAM(dict(conf))
    siam = pickle.loads(pickle.dumps(siam))  # as sent to the nnU-Net workers
    return ConfigurationManager(dict(conf)), siam


def _cases():
    rng = np.random.default_rng(0)
    for n in (2, 3, 9, 40):  # every voxel on a boundary, many ties between 3 labels
        yield f'random{n}', rng.integers(0, n, (20, 18, 15))
    blocks = np.kron(rng.integers(0, 9, (10, 9, 8)), np.ones((2, 2, 2), int))
    yield 'blocks', blocks + (rng.random(blocks.shape) < 0.3) * rng.integers(1, 3, blocks.shape)
    planes = np.zeros((20, 18, 15), int)
    planes[:, 10, :] = 1
    planes[5, :, :] = 2
    planes[:, :, 7] = 3
    yield 'thin_planes', planes
    yield 'odd_shape', rng.integers(0, 9, (17, 13, 21))


def _resample(manager, lab, factor):
    seg = lab.astype(np.float32)[None]
    new_shape = [int(round(s * factor)) for s in lab.shape]
    return np.asarray(manager.resampling_fn_seg(seg, new_shape, [0.5 * factor] * 3, [0.5] * 3))


@pytest.mark.parametrize('name,lab', list(_cases()))
def test_factor2_same_labels(name, lab):
    default, siam = _managers()
    a, b = _resample(default, lab, 2), _resample(siam, lab, 2)
    assert b.dtype != a.dtype  # torch path taken (int8 instead of float32)
    np.testing.assert_array_equal(a, b)


def test_other_factor_default_path():
    default, siam = _managers()
    lab = np.random.default_rng(1).integers(0, 9, (20, 18, 15))
    a, b = _resample(default, lab, 1.4), _resample(siam, lab, 1.4)
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('seg_kwargs', [dict(MODEL4_SEG_KWARGS, order=3), dict(MODEL4_SEG_KWARGS, order=0)])
def test_plans_without_torch_equivalent_default_path(seg_kwargs):
    default, siam = _managers(seg_kwargs)
    lab = np.random.default_rng(2).integers(0, 9, (12, 10, 8))
    a, b = _resample(default, lab, 2), _resample(siam, lab, 2)
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(a, b)


def test_seg_tiebreak_of_the_plans_forwarded():
    default, siam = _managers(dict(MODEL4_SEG_KWARGS, seg_tiebreak='highest'))
    lab = np.random.default_rng(3).integers(0, 9, (20, 18, 15))
    a, b = _resample(default, lab, 2), _resample(siam, lab, 2)
    assert b.dtype != a.dtype
    np.testing.assert_array_equal(a, b)
