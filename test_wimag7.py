"""Offline checks for the compact matcher, independent of saved predictions."""
import numpy as np
import pytest
import torch

import fingerprint_nca as fm
import run_wimag7 as seven
from test_matcher import scans


def test_compact_channels_and_masks():
    scan = scans()
    ids = torch.arange(35) % 4  # Cross the CPU evidence matrix's 32-row tile boundary.
    old = fm.evidence_matrix(scan, ids)
    x = fm.evidence_matrix(scan, ids, compact=True)
    expected = old[..., [0, 1, 2, 7, 8, 9, 10]]
    assert x.shape == (35, 35, 7)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)
    assert seven.MASKS == {'drop_common': [0], 'drop_strong': [1, 2]}
    for name in seven.VARIANTS:
        masked = expected.clone()
        masked[..., seven.MASKS.get(name, [])] = 0
        torch.testing.assert_close(seven.variant_inputs(x, name), masked)
        torch.testing.assert_close(x, expected)
    with pytest.raises(ValueError):
        seven.variant_inputs(old, seven.FULL)
    with pytest.raises(ValueError):
        seven.variant_inputs(x, 'drop_difference')


def test_compact_parameters_and_linear_control():
    specs = seven.model_info()
    assert {k: (v['width'], v['parameters']) for k, v in specs.items()} == {
        seven.FULL: (7, 289), 'drop_common': (7, 289), 'drop_strong': (7, 289),
        'no_magnetic': (4, 193), 'fixed_beta': (7, 216),
        'planar_mse': (7, 289), 'linear': (7, 80),
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        full = fm.make_matcher(7, True, False, 'cpu')
        order = torch.randperm(531)
        torch.manual_seed(42)
        linear = fm.make_matcher(7, True, True, 'cpu')
        torch.testing.assert_close(torch.randperm(531), order)
        torch.testing.assert_close(full.temperature.state_dict(), linear.temperature.state_dict())
        assert full.scorer[0].weight.shape == (24, 7)
        assert full.temperature[0].weight.shape == (8, 7)
        assert linear.scorer.weight.shape == (1, 7) and linear.scorer.bias is None


def test_compact_neighbor_mask_and_shared_coordinates(monkeypatch):
    scan = scans()
    ids = torch.arange(4)
    x = fm.evidence_matrix(scan, ids, compact=True)
    valid = fm.training_mask(scan.floor, torch.tensor([0, 0, 1, 2]), ids[:3], ids)
    w = fm.make_matcher(7, True, False, 'cpu')(x[:3], valid)
    assert w[0].tolist() == [0., 0., 1., 0.]  # Same site and different floor excluded.
    assert w[~valid].eq(0).all()
    torch.testing.assert_close(w.sum(1), torch.ones(3))

    monkeypatch.setattr(fm, 'EPOCHS', 2)
    scan.floor[3] = 4
    xy = np.array([[0., 0.], [4., 1.], [1., 3.]], dtype=np.float32)
    args = (scan.floor, ids[:3], ids[3:], xy, np.arange(3), 42)
    pred, weights = fm.fit_predict(x, *args, return_weights=True)
    assert weights.shape == (1, 3) and pred.shape == (1, 2)
    assert np.isfinite(weights).all() and (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(1), 1., atol=1e-6)
    np.testing.assert_allclose(pred, weights @ xy, atol=1e-6)
    before = fm.fit_predict(x, *args, use_magnet=False)
    x[..., 4:] += 100
    np.testing.assert_array_equal(before, fm.fit_predict(x, *args, use_magnet=False))
