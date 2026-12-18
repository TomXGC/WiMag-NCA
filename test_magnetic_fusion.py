"""Small CPU tests for the magnetic bank, gated correction and fold runner."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import fingerprint_nca as fm
import magnetic_fusion as mag
import run_fusion as runner


def fixture_bank():
    # Five training scans, the first two sharing a site, then two queries.
    field = torch.zeros(7, 3)
    field[:, 0] = torch.tensor([1., 1., 3., 5., 7., 12., 15.])
    scan = fm.Scan(torch.zeros(7, 1), field, torch.ones(7), torch.zeros(7))
    xy = torch.tensor([[0., 0.], [0., 0.], [2., 0.], [6., 0.], [8., 0.]])
    return scan, xy, torch.tensor([0, 0, 1, 2, 3])


def test_map_excludes_same_site_from_both_numerator_and_denominator():
    scan, xy, sites = fixture_bank()
    raw, smooth, scale = mag.magnetic_bank(scan, xy, sites, radius=4.)
    assert raw.shape == smooth.shape == (7, 5, 3)
    assert scale == pytest.approx([2 * 1.4826, 2 * 1.4826, 1.])
    excluded = sites[:, None] == sites[None, :]
    assert raw[:5][excluded].eq(0).all() and smooth[:5][excluded].eq(0).all()
    # Independently average over valid references only, including for held-out rows.
    for i in range(7):
        valid = sites != sites[i] if i < len(sites) else torch.ones(5, dtype=torch.bool)
        for j in torch.where(valid)[0]:
            w = (-(xy[valid] - xy[j]).square().sum(1) / 32).exp()
            expected = (w[:, None] * raw[i, valid]).sum(0) / w.sum()
            torch.testing.assert_close(smooth[i, j], expected)
    assert torch.isfinite(smooth).all() and smooth.min() >= 0 and smooth.max() <= 1
    assert raw[0, 2, 0].item() == pytest.approx(1 / (1 + (2 / scale[0])**2))


def test_one_query_cannot_change_another_query_or_training_scales():
    scan, xy, sites = fixture_bank()
    raw, smooth, scale = mag.magnetic_bank(scan, xy, sites)
    scan.magnetic[-1] = torch.tensor([0., 0., -1e5])
    after, mapped, new_scale = mag.magnetic_bank(scan, xy, sites)
    assert new_scale == scale
    torch.testing.assert_close(after[:-1], raw[:-1], rtol=0, atol=0)
    torch.testing.assert_close(mapped[:-1], smooth[:-1], rtol=0, atol=0)
    assert not torch.equal(after[-1], raw[-1])
    with pytest.raises(ValueError):
        mag.magnetic_bank(scan, xy, torch.zeros_like(sites))
    with pytest.raises(ValueError):
        mag.magnetic_bank(scan, xy, sites, radius=0)


@pytest.mark.parametrize('dropped,kept', [([0], [1, 2]), ([1, 2], [0])])
def test_gate_cannot_recover_a_dropped_feature(dropped, kept):
    x = torch.tensor([.25, .5, 1., 1., 2., 3., 4.]).repeat(4, 4, 1)
    m = torch.tensor([0., .5, 1.]).repeat(4, 2, 1)
    fused = mag.fuse_inputs(x, m, dropped)
    assert fused[:, :, dropped].eq(0).all() and fused[:, 2:].eq(0).all()
    support = x[:, :2, kept].mean(2, keepdim=True)
    torch.testing.assert_close(fused[:, :2, 4:], support * (m - .5))
    x[..., dropped] = 1e4
    x[..., 4:] = -1e4  # Legacy magnetic channels must also be ignored.
    torch.testing.assert_close(mag.fuse_inputs(x, m, dropped), fused)
    ungated = mag.fuse_inputs(x, m, dropped, gate=False)
    torch.testing.assert_close(ungated[:, :2, 4:], m - .5)
    x[..., :3] = 0.
    assert mag.fuse_inputs(x, m)[..., 4:].eq(0).all()


@pytest.mark.parametrize('adaptive,linear', [(True, False), (False, False), (True, True)])
def test_neutral_residual_matches_wifi_and_mask_has_finite_gradients(adaptive, linear):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        control = fm.make_matcher(4, adaptive, linear, 'cpu')
        order = torch.randperm(13)
        torch.manual_seed(47)
        net = mag.MagneticResidual(7, adaptive, linear, 'cpu')
        torch.testing.assert_close(torch.randperm(13), order)
        torch.testing.assert_close(control.state_dict(), net.wifi.state_dict())
        x = torch.rand(2, 4, 7)
    mask = torch.tensor([[False, False, True, True], [True, False, True, False]])
    x[..., 4:] = 0.
    base = control(x[..., :4], mask)
    torch.testing.assert_close(net(x, mask), base)
    x[:, 2, 4:] = .5
    x.requires_grad_()
    w = net(x, mask)
    assert w[~mask].eq(0).all() and (w[:, 2] > base[:, 2]).all()
    torch.testing.assert_close(w.sum(1), torch.ones(2))
    w[:, 2].sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[~mask].eq(0).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.gains.grad.gt(0).all()


def test_tiny_fold_preserves_both_original_controls(monkeypatch):
    monkeypatch.setattr(fm, 'EPOCHS', 1)
    scan, xy, sites = fixture_bank()
    cols = ['WAP0001', 'WAP0002', 'GeoX', 'GeoY', 'GeoZ']
    raw = pd.DataFrame(scan.magnetic.numpy(), columns=cols[2:])
    raw[cols[0]] = [-50., -51., -60., -80., -76., -55., -71.]
    raw[cols[1]] = [-91., -80., -65., -60., -51., -70., -55.]
    raw['FloorID'], raw['Model'] = 1, 'device'
    fold = SimpleNamespace(outer=np.arange(5), test=np.arange(5, 7), number=1)
    meta = pd.DataFrame({'point': np.r_[sites.numpy(), 4, 5]})
    # Only training coordinates are provided, so reading held-out positions would fail.
    preds, w, info = runner.train_fold(raw, meta, xy.numpy(), fold, cols, 'cpu')
    specs = runner.experiment()['variants']
    assert set(preds) == set(specs) | {runner.CONTROL}
    assert set(info['magnetic_gains']) == set(specs) - {'no_magnetic'}
    assert not specs['no_map']['smooth'] and specs['no_map']['gate']
    assert not specs['no_gate']['gate'] and specs['no_gate']['smooth']
    np.testing.assert_allclose(preds[runner.FULL], w @ xy.numpy(), atol=1e-6)
    original = fm.Scan.from_frame(raw, 'cpu')
    ids = torch.arange(len(raw))
    evidence = fm.evidence_matrix(original, ids, compact=True)
    for key, use_mag in [(runner.CONTROL, True), ('no_magnetic', False)]:
        expected = fm.fit_predict(evidence, original.floor, ids[:5], ids[5:], xy.numpy(),
                                  sites.numpy(), runner.old.SEED, use_magnet=use_mag)
        np.testing.assert_array_equal(preds[key], expected)
