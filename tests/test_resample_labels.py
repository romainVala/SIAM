"""Resampling of the previous stage labels (cascade) : ConfigurationManagerSIAM must give the labels of nnU-Net's default
resampling (for a factor 2, exactly ; else except ties). No model nor data needed : python -m pytest tests"""
import pickle

import numpy as np
import pytest
from skimage.transform import resize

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


@pytest.mark.parametrize('factor', [1.4, 1.5, 0.7, 1.13])
@pytest.mark.parametrize('name,lab', list(_cases()))
def test_other_factor_same_labels_except_ties(name, lab, factor):
    default, siam = _managers()
    a, b = _resample(default, lab, factor)[0], _resample(siam, lab, factor)[0]
    assert b.dtype != a.dtype  # torch path taken
    where = np.nonzero(a != b)
    if len(where[0]):  # nearly the same score : the torch ones are float16, rounded by at most 2 ** -12 each
        scores = {c: resize((lab == c).astype(float), a.shape, 1, mode='edge', anti_aliasing=False)[where]
                  for c in np.unique(lab)}
        best = np.max(list(scores.values()), axis=0)
        for labels in (a[where], b[where]):
            np.testing.assert_allclose([scores[c][i] for i, c in enumerate(labels)], best, rtol=0, atol=2 ** -11 + 1e-5)


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('thickness,planes', [(5., 90), (4.9, 88), (2., 36)])
def test_thick_slices_same_labels_except_ties(axis, thickness, planes):
    """in the plane, then nearest slice"""
    default, siam = _managers()
    lab = np.kron(np.random.default_rng(4).integers(0, 9, (9, 9, 8)), np.ones((1, 3, 3), int))
    args = np.moveaxis(lab, 0, axis).astype(np.float32)[None], np.insert([38, 34], axis, planes), \
        np.insert([.7, .7], axis, thickness), [.5] * 3
    a, b = [np.moveaxis(np.asarray(m.resampling_fn_seg(args[0].copy(), *args[1:]))[0], axis, 0) for m in (default, siam)]
    assert b.dtype != a.dtype and a.shape == b.shape == (planes, 38, 34)
    assert np.mean(a != b) < 1e-3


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
