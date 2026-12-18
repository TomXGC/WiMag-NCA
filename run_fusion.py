"""Refit the bounded WiMag-NCA magnetic correction, all controls, and three baselines."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import fingerprint_nca as fm
from magnetic_fusion import MagneticResidual, MAG_CHANNELS, RADIUS_M, magnetic_bank, fuse_inputs
import run_wimag7 as old
from ilc_data import ROOT, RESULTS

OUT = ROOT / 'results_fusion'
FULL = 'WiMag-NCA-Fusion'
MAIN = old.MAIN[:-1]+[FULL]
# Each ablation changes one mechanism from the new full model. No outer-fold tuning.
VARIANTS = {FULL: {}, 'drop_common': {}, 'drop_strong': {}, 'no_magnetic': {'use_magnet': False},
            'fixed_beta': {'adaptive': False}, 'planar_mse': {'mse_only': True},
            'linear': {'linear': True}, 'no_map': {}, 'no_gate': {}}
CONTROL = 'original_7'


def experiment():
    specs = {}
    for name, opts in VARIANTS.items():
        active = opts.get('use_magnet', True)
        width = 7 if active else 4
        factory = MagneticResidual if active else fm.make_matcher
        net = factory(width, opts.get('adaptive', True), opts.get('linear', False), 'cpu')
        specs[name] = dict(parameters=sum(p.numel() for p in net.parameters()), width=width,
                           masked=old.MASKS.get(name, []), smooth=active and name!='no_map',
                           gate=active and name!='no_gate', **opts)
    return dict(channels=old.CHANNELS[:4]+list(MAG_CHANNELS), radius_m=RADIUS_M,
                controls=[CONTROL], variants=specs, control_params={CONTROL: 289})


def train_fold(raw, meta, xy, fold, cols, device, *, base_seed=old.SEED):
    idx = np.r_[fold.outer, fold.test]
    n = len(fold.outer)
    scan = fm.Scan.from_frame(raw.iloc[idx][cols+['FloorID', 'Model']], device)
    ids = torch.arange(len(idx), device=device)
    features = fm.evidence_matrix(scan, ids, compact=True)
    tr_xy, tr_sites = xy[fold.outer], meta.point.to_numpy()[fold.outer]
    raw_mag, local_mag, scale = magnetic_bank(scan, tr_xy, tr_sites)
    args = (scan.floor, ids[:n], ids[n:], tr_xy, tr_sites, base_seed + fold.number-1)
    preds = {CONTROL: fm.fit_predict(features, *args)}
    gains = {}
    for name, opts in VARIANTS.items():
        if name == 'no_magnetic':
            preds[name] = fm.fit_predict(features, *args, **opts)
            continue
        inputs = fuse_inputs(features, raw_mag if name == 'no_map' else local_mag,
                             old.MASKS.get(name, []), gate=name!='no_gate')
        trained = []
        def factory(*params):
            trained.append(MagneticResidual(*params))
            return trained[0]
        result = fm.fit_predict(inputs, *args, matcher_factory=factory, return_weights=name==FULL, **opts)
        gains[name] = trained[0].gains.detach().sigmoid().cpu().tolist()
        if name == FULL:
            preds[name], weights = result
        else:
            preds[name] = result
    for p in preds.values():
        if p.shape != (len(fold.test), 2) or not np.isfinite(p).all():
            raise ValueError('Invalid prediction in fusion run')
    return preds, weights, dict(magnetic_scales=scale, magnetic_gains=gains)


def run(snapshot, device, out=OUT):
    if out.resolve() in {p.resolve() for p in (snapshot, RESULTS, old.OUT, ROOT/'results_wimag_studies')}:
        raise ValueError('Refusing to overwrite another experiment')
    old.run_matched(snapshot, device, out, experiment(), train_fold,
                    extra_sources=('magnetic_fusion.py', 'run_fusion.py'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--train-only', action='store_true')
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2, user_api='blas'):
        run(a.snapshot, torch.device(a.device), a.out)
    if not a.train_only:
        from analyze_fusion import analyze
        analyze(a.out)

