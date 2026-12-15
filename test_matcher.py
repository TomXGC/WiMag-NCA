"""Tests of missing access points, neighbor weights and coordinate supervision."""
import numpy as np
import pytest
import torch

import fingerprint_nca as fm


def scans():
    return fm.Scan(
        torch.tensor([[-50., -110., -110.], [-110., -60., -110.],
                      [-56., -60., -110.], [-110., -110., -110.]]),
        torch.tensor([[1., 2., 3.], [5., 1., 2.], [0., 0., 3.], [1., 2., 3.]]),
        torch.tensor([4, 4, 4, 5]), torch.tensor([0, 1, 1, 0]))


def test_missing_radios_never_vote_as_matches():
    scan = scans()
    ids = torch.arange(4)
    evidence = fm.evidence_matrix(scan, ids)
    assert evidence.shape == (4, 4, 11)
    assert torch.isfinite(evidence).all()
    torch.testing.assert_close(evidence, evidence.transpose(0, 1))
    torch.testing.assert_close(evidence[0, 1, :7], torch.zeros(7))
    torch.testing.assert_close(evidence[3, :, :7], torch.zeros(4, 7))
    assert evidence[0, 2, 0].item() == pytest.approx(2 ** -.5)
    assert evidence[0, 2, 3].item() == pytest.approx(2 ** -.5 * np.exp(-4))
    assert evidence[0, 2, 5] > evidence[0, 2, 3]


def test_remove_every_scan_from_same_point_before_scaling():
    floor = torch.tensor([4, 4, 4, 4, 5])
    sites = torch.tensor([0, 0, 1, 2, 3])
    valid = fm.training_mask(floor, sites, torch.tensor([0, 3]), torch.tensor([4, 3, 2, 1, 0]))
    assert valid.tolist() == [[False, True, True, False, False],
                              [False, False, True, True, True]]
    net = fm.FingerprintNCA()
    pair = torch.randn(2, 5, fm.WIDTH, requires_grad=True)
    w = net(pair, valid)
    torch.testing.assert_close(w.sum(1), torch.ones(2))
    assert w[~valid].eq(0).all()
    w[:, 2].sum().backward()
    assert torch.isfinite(pair.grad).all() and pair.grad[~valid].eq(0).all()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_local_objective_penalizes_two_far_votes_with_correct_centroid():
    coords = torch.tensor([[-5., 0.], [5., 0.], [-1., 0.], [1., 0.]])
    query = torch.zeros((1, 2))
    far = torch.tensor([[.5, .5, 0., 0.]])
    near = torch.tensor([[0., 0., .5, .5]])
    for w in [far, near]:
        assert fm.spatial_loss(w, coords, query, mse_only=True) == 0
    assert fm.spatial_loss(far, coords, query, mse_only=False) > fm.spatial_loss(
        near, coords, query, mse_only=False)


def test_queries_cannot_become_references(monkeypatch):
    # Alter every pair involving a second held-out scan. Prediction 1 must be identical.
    monkeypatch.setattr(fm, 'EPOCHS', 2)
    scan = scans()
    scan.floor[3] = 4
    evidence = fm.evidence_matrix(scan, torch.arange(4))
    args = (scan.floor, torch.tensor([0, 1]), torch.tensor([2, 3]),
            np.array([[3., 1.], [1., 0.]]), np.array([0, 1]), 42)
    before = fm.fit_predict(evidence, *args)
    evidence[3, :] = 30.
    evidence[:, 3] = 30.
    after = fm.fit_predict(evidence, *args)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_allclose(before[:, 0], 1 + 2 * before[:, 1], atol=1e-6)
    scan.floor[3] = 5
    with pytest.raises(ValueError, match='floor'):
        fm.fit_predict(evidence, *args)
