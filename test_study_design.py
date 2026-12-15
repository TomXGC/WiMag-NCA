"""Check controls and the seven evidence channels independently of the CSV summaries."""
import numpy as np
import torch
import pytest

import fingerprint_nca as fm
from run_wimag_studies import make_model, inputs_for, GROUPS, MODELS
from analyze_wimag_studies import spatial_spread


def test_seven_evidence_channels_and_masking():
    signals=torch.tensor([[-42.,-80.,-110.],[-47.,-78.,-55.]])
    scan=fm.Scan(signals, torch.tensor([[1.,2.,3.],[3.,4.,5.]]),
                 torch.tensor([-1,-1]), torch.tensor([0,0]))
    pair=fm.pair_evidence(scan,torch.tensor([0]),torch.tensor([1]))
    x=signals.numpy()
    mask=(x>-110).astype(float)
    power=np.maximum(x+100.,0.).astype(float)
    def products(v):
        return v[0]*v[1]/(np.linalg.norm(v[0])*np.linalg.norm(v[1]))
    expected=[products(v).sum() for v in [mask,power,power**2]]
    for width in (3,8):
        agreement=np.exp(-np.square((x[0]-x[1])/width))
        expected.extend((products(v)*agreement).sum() for v in [mask,power])
    np.testing.assert_allclose(pair[0,0,:7].numpy(),expected,rtol=1e-6)
    assert GROUPS == dict(drop_common=[0],drop_strong=[1,2],drop_difference=[3,4,5,6])
    for variant in MODELS:
        before=pair.clone()
        altered=inputs_for(pair,variant)
        expected=before.clone()
        expected[...,GROUPS.get(variant,[])]=0.
        torch.testing.assert_close(before,pair)
        torch.testing.assert_close(altered,expected)
        torch.testing.assert_close(altered[...,7:],before[...,7:])


def test_matching_temperature_weights_and_batch_permutations():
    for seed in range(42,47):
        control=make_model('full',seed,'cpu')
        order=torch.randperm(531)
        for variant in MODELS:
            model=make_model(variant,seed,'cpu')
            torch.testing.assert_close(order,torch.randperm(531))
            for a,b in zip(control.temperature.parameters(), model.temperature.parameters(),strict=True):
                torch.testing.assert_close(a,b)
            if variant=='linear':
                assert isinstance(model.scorer,torch.nn.Linear)
                assert tuple(model.scorer.weight.shape)==(1,11) and model.scorer.bias is None
            else:
                for a,b in zip(control.scorer.parameters(),model.scorer.parameters(),strict=True):
                    torch.testing.assert_close(a,b)


def test_spread_example_and_invalid_inputs():
    points=np.array([[0.,0.],[6.,8.]])
    w=np.array([[.5,.5],[1.,0.]])
    p=w@points
    np.testing.assert_allclose(spatial_spread(w,points,p),[5.,0.])
    with pytest.raises(ValueError):
        spatial_spread(w,points,p[:1])
    with pytest.raises(ValueError):
        spatial_spread(-w,points,p)
