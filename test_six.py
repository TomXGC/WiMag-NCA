"""CPU invariants of the six-channel matcher. No downloaded data required."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
import fingerprint_nca as fm
from magnetic_fusion import MagneticResidual
from test_magnetic_fusion import fixture_bank
from test_matcher import scans
import run_six as six


def test_raw_wi_fi_features_never_include_common_or_difference_channels():
    scan = scans()
    radio = six.radio_evidence(scan,3)
    assert radio.shape == (4,3,3)
    legacy = fm.evidence_matrix(scan,torch.arange(4))
    torch.testing.assert_close(radio,legacy[:,:3,[1,2,7]])
    assert torch.isfinite(radio).all()
    assert radio[3,:,:2].eq(0).all()
    # A very weak observed AP counts for ordinary overlap only.
    scan.rss[3,0] = -105
    torch.testing.assert_close(radio,six.radio_evidence(scan,3))
    assert fm.evidence_matrix(scan,torch.arange(4))[3,0,0] > 0
    with pytest.raises(ValueError):
        six.radio_evidence(scan,0)


def test_gate_only_uses_two_available_strong_channels():
    wireless = torch.tensor([.3,.9,1.]).repeat(4,2,1)
    magnetic = torch.tensor([0.,.5,.6]).repeat(4,2,1)
    full = six.six_inputs(wireless, magnetic, six.FULL)
    assert full.shape == (4,2,6)
    torch.testing.assert_close(full[...,:3],wireless)
    torch.testing.assert_close(full[...,3:],.6*(magnetic-.5))
    drop = six.six_inputs(wireless,magnetic,'drop_strong')
    assert drop[...,:2].eq(0.).all()
    torch.testing.assert_close(drop[...,3:],magnetic-.5)
    torch.testing.assert_close(six.six_inputs(wireless,magnetic,'no_gate')[...,3:],magnetic-.5)
    wireless[...,:2] = -100.
    torch.testing.assert_close(drop,six.six_inputs(wireless,magnetic,'drop_strong'))
    with pytest.raises(ValueError):
        six.six_inputs(wireless,magnetic,'drop_common')


def test_six_network_dimensions_and_gradients():
    specs = six.experiment()
    assert specs['channels']==['strong','strong_squared','same_phone','field_norm','xy_norm','device_z']
    assert {name:item['parameters'] for name,item in specs['variants'].items()} == {
        six.FULL:164,'drop_strong':164,'fixed_beta':123,'no_magnetic':161,'linear':47,
        'no_map':164,'no_gate':164,'planar_mse':164}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        net = MagneticResidual(6,True,False,'cpu')
        torch.manual_seed(123)
        wifi = fm.make_matcher(3,True,False,'cpu')
        torch.testing.assert_close(wifi.state_dict(),net.wifi.state_dict())
        assert net.wifi.scorer[0].weight.shape==(24,3)
        assert net.wifi.temperature[0].weight.shape==(8,3)
        x = torch.rand(2,3,6)
    allowed = torch.tensor([[True,False,True],[True,True,False]])
    x[...,3:] = 0.
    torch.testing.assert_close(net(x,allowed),wifi(x[...,:3],allowed))
    x[:,0,3:] = .5
    x.requires_grad_()
    w = net(x,allowed)
    assert w[~allowed].eq(0).all()
    torch.testing.assert_close(w.sum(1),torch.ones(2))
    w[:,0].sum().backward()
    assert net.gains.grad.gt(0).all()
    assert torch.isfinite(x.grad).all() and x.grad[~allowed].eq(0).all()


def test_train_only_coordinates_and_noninteracting_queries(monkeypatch):
    monkeypatch.setattr(fm,'EPOCHS',1)
    scan,xy,sites = fixture_bank()
    cols = ['WAP0001','WAP0002','GeoX','GeoY','GeoZ']
    raw = pd.DataFrame(scan.magnetic.numpy(),columns=cols[2:])
    raw[cols[0]] = [-50.,-51.,-60.,-80.,-76.,-55.,-71.]
    raw[cols[1]] = [-91.,-80.,-65.,-60.,-51.,-70.,-55.]
    raw['FloorID'],raw['Model'] = 1,'device'
    f = SimpleNamespace(outer=np.arange(5),test=np.arange(5,7),number=1)
    meta = pd.DataFrame({'point':np.r_[sites.numpy(),4,5]})
    args = (meta,xy.numpy(),f,cols,'cpu')
    preds,w,_ = six.train_fold(raw,*args)
    assert set(preds)==set(six.VARIANTS)|set(six.CONTROLS)
    np.testing.assert_allclose(preds[six.FULL],w@xy.numpy(),atol=1e-6)
    raw.loc[6,cols] = [-100.,-34.,119.,-110.,562.]
    after,ww,_ = six.train_fold(raw,*args)
    np.testing.assert_allclose(w[0],ww[0],rtol=0,atol=0)
    for name in preds:
        np.testing.assert_allclose(preds[name][0],after[name][0],rtol=0,atol=0)
    raw.loc[:,cols[2:]] = 0.
    no_fields,_,_ = six.train_fold(raw,*args)
    np.testing.assert_array_equal(no_fields['no_magnetic'],after['no_magnetic'])

