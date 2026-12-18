"""Six-input WiMag-NCA and matched seven-input controls on exactly the same routes."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import fingerprint_nca as fm
from magnetic_fusion import MagneticResidual, MAG_CHANNELS, RADIUS_M, magnetic_bank, fuse_inputs
import run_wimag7 as old
from ilc_data import ROOT, RESULTS

OUT = ROOT/'results_six'
FULL = 'WiMag-NCA-6'
MAIN = old.MAIN[:-1]+[FULL]
CONTROLS = ['fusion_7','masked_7']
VARIANTS = {FULL: {}, 'drop_strong': {}, 'no_magnetic': {'use_magnet': False},
            'fixed_beta': {'adaptive': False}, 'planar_mse': {'mse_only': True},
            'linear': {'linear': True}, 'no_map': {}, 'no_gate': {}}


@torch.no_grad()
def radio_evidence(scan, n):
    """No ordinary overlap channel and no difference channels are created."""
    if not 0 < n < len(scan.rss):
        raise ValueError('Expected training references followed by test samples')
    raw = (scan.rss + 100).clamp_min(0)
    linear = F.normalize(raw,dim=1)
    squared = F.normalize(raw.square(),dim=1)
    same = scan.phone[:,None].eq(scan.phone[None,:n]).float()
    return torch.stack([linear @ linear[:n].T, squared @ squared[:n].T, same],dim=2)


@torch.no_grad()
def six_inputs(radio, magnetic, name):
    if name not in VARIANTS or radio.shape != magnetic.shape or radio.shape[-1]!=3:
        raise ValueError('Inconsistent inputs for six-dimensional model')
    if name == 'drop_strong':
        radio = radio.clone()
        radio[..., :2] = 0.
    # With both similarities removed there is no wireless evidence for gating.
    gate = 1. if name in ('no_gate','drop_strong') else radio[...,:2].mean(2,keepdim=True).clamp(0.,1.)
    return torch.cat([radio,gate*(magnetic-.5)],dim=2)


def experiment():
    specs = {}
    for name, opt in VARIANTS.items():
        mag = opt.get('use_magnet',True)
        width = 6 if mag else 3
        factory = MagneticResidual if mag else fm.make_matcher
        net = factory(width,opt.get('adaptive',True),opt.get('linear',False),'cpu')
        specs[name] = dict(width=width, parameters=sum(p.numel() for p in net.parameters()),
                           masked=[0,1] if name=='drop_strong' else [],
                           gate=mag and name not in ('drop_strong','no_gate'),
                           smooth=mag and name!='no_map', **opt)
    return dict(channels=['strong','strong_squared','same_phone',*MAG_CHANNELS],
                radius_m=RADIUS_M, variants=specs, controls=CONTROLS,
                control_params={name:196 for name in CONTROLS})


def train_fold(raw, meta, xy, fold, cols, device, *, base_seed=old.SEED):
    idx = np.r_[fold.outer,fold.test]
    n = len(fold.outer)
    scan = fm.Scan.from_frame(raw.iloc[idx][cols+['FloorID','Model']],device)
    ids = torch.arange(len(idx),device=device)
    radio = radio_evidence(scan,n)
    tr_xy, sites = xy[fold.outer], meta.point.to_numpy()[fold.outer]
    raw_mag, local_mag, scale = magnetic_bank(scan,tr_xy,sites)
    args = (scan.floor,ids[:n],ids[n:],tr_xy,sites,base_seed+fold.number-1)
    predictions, gains = {}, {}
    for name, opts in VARIANTS.items():
        z = six_inputs(radio, raw_mag if name=='no_map' else local_mag, name)
        if name == 'no_magnetic':
            predictions[name] = fm.fit_predict(z,*args,**opts)
            continue
        nets = []
        def make(*params):
            nets.append(MagneticResidual(*params))
            return nets[0]
        result = fm.fit_predict(z,*args,matcher_factory=make,return_weights=name==FULL,**opts)
        gains[name] = nets[0].gains.detach().sigmoid().cpu().tolist()
        if name == FULL:
            predictions[name],weights = result
        else:
            predictions[name] = result
    # Only these controls use the older seven-channel pipeline.
    legacy = fm.evidence_matrix(scan,ids,compact=True)
    for name, dropped in zip(CONTROLS, [[],[0]],strict=True):
        prior = fuse_inputs(legacy,local_mag,dropped)
        if dropped:
            torch.testing.assert_close(prior[:,:n,1:], six_inputs(radio,local_mag,FULL), atol=2e-6, rtol=1e-5)
        predictions[name] = fm.fit_predict(prior,*args,matcher_factory=MagneticResidual)
    for p in predictions.values():
        if p.shape != (len(fold.test),2) or not np.isfinite(p).all():
            raise ValueError('Invalid prediction')
    return predictions, weights, dict(magnetic_scales=scale, magnetic_gains=gains)


def run(snapshot, device, out=OUT):
    if out.resolve() in {p.resolve() for p in (snapshot,RESULTS,old.OUT,ROOT/'results_fusion',ROOT/'results_wimag_studies')}:
        raise ValueError('Refusing to overwrite another experiment')
    old.run_matched(snapshot,device,out,experiment(),train_fold,
                    extra_sources=('magnetic_fusion.py','run_six.py'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=RESULTS)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--train-only',action='store_true')
    a=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2,user_api='blas'):
        run(a.snapshot,torch.device(a.device),a.out)
    if not a.train_only:
        from analyze_six import analyze
        analyze(a.out)

