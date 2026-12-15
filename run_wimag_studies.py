"""Reproduce the B1 comparator, three matched feature ablations and a linear scorer.

The original course project (including its hashed scripts and predictions) is
read-only. Use analyze_wimag_studies.py to redo the diagnostics without fitting.
"""
import argparse
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn

import fingerprint_nca as fm
from ilc_data import ROOT, RESULTS, checksum
from run_ilc import SEED, MIN_TRAIN_SEEN, active_columns, load_features, split_checked

OUT = ROOT / 'results_wimag_studies'
# Zero-based columns, in the order used by fingerprint_nca.pair_evidence.
GROUPS = {'drop_common': [0], 'drop_strong': [1, 2], 'drop_difference': [3, 4, 5, 6]}
MODELS = ('full', *GROUPS, 'linear')
LR = 0.025


def make_model(variant, seed, device):
    if variant not in MODELS:
        raise ValueError(variant)
    torch.manual_seed(seed)
    net = fm.FingerprintNCA()
    if variant == 'linear':
        # Initialize the same temperature network as in the nonlinear run.
        # Restore the RNG stream after creating the new CPU layer: identical batches.
        with torch.random.fork_rng(devices=[]):
            net.scorer = nn.Linear(fm.WIDTH, 1, bias=False)
    return net.to(device)


def inputs_for(features, variant):
    if variant not in MODELS:
        raise ValueError(variant)
    if variant not in GROUPS:
        return features
    # Constant zeros remove the information for BOTH networks. Identical fan-in,
    # parameters, optimizer settings and initialization for all feature ablations.
    masked = features.clone()
    masked[..., GROUPS[variant]] = 0.
    return masked


def fit_variant(variant, features, floors, n_train, train_coords, train_points, seed):
    """Same update sequence as fm.fit_predict; return test weights for the control."""
    if not 1 < n_train <= fm.MAX_REFERENCES:
        raise ValueError('This fixed protocol uses the whole B1 training bank.')
    device = features.device
    net = make_model(variant, seed, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR)
    x = inputs_for(features, variant)
    coords = torch.as_tensor(train_coords, dtype=torch.float32, device=device)
    groups = torch.as_tensor(train_points, device=device)
    if coords.shape != (n_train, 2) or groups.shape != (n_train,):
        raise ValueError('Unexpected training coordinates or group IDs')
    train, test = torch.arange(len(floors), device=device).split([n_train, len(floors)-n_train])
    local_floors = floors[train]
    refs = torch.arange(n_train, device=device)
    for _ in range(fm.EPOCHS):
        order = torch.randperm(n_train, device=device)
        for batch in order.split(fm.BATCH):
            valid = fm.training_mask(local_floors, groups, batch, refs)
            if not valid.any(1).all():
                raise ValueError('Empty neighborhood')
            w = net(x[train[batch, None], train[refs]], valid)
            loss = fm.spatial_loss(w, coords[refs], coords[batch], mse_only=False)
            if not torch.isfinite(loss):
                raise FloatingPointError(variant)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    net.eval()
    predictions, weights = [], []
    with torch.inference_mode():
        for chunk in test.split(fm.BATCH):
            valid = floors[chunk, None] == local_floors
            w = net(x[chunk[:, None], train], valid)
            if not (torch.isfinite(w).all() and (w >= 0).all()
                    and torch.allclose(w.sum(1), torch.ones_like(w[:, 0]), atol=1e-5)):
                raise FloatingPointError('Invalid neighbor weights')
            predictions.append(w @ coords)
            if variant == 'full':
                weights.append(w)
    return (torch.cat(predictions).cpu().numpy().astype(float),
            torch.cat(weights).cpu().numpy() if weights else None,
            sum(p.numel() for p in net.parameters()))


def run(device, out=OUT):
    original = json.loads((RESULTS/'run_manifest.json').read_text(encoding='utf8'))
    assert (original['seed'], original['WiMag_epochs'], original['wifi_min_occurrence']) == (
        SEED, fm.EPOCHS, MIN_TRAIN_SEEN)
    for name, digest in original['sha256'].items():
        if checksum(ROOT/name) != digest:
            raise ValueError(f'Changed source or data: {name}')
    raw, meta = load_features(offline=True)
    xy = meta[['x', 'y']].to_numpy()
    control = pd.read_csv(RESULTS/'oof_predictions.csv')
    control = control[control.model == 'WiMag-NCA'].set_index('row_id', verify_integrity=True)
    assert len(control) == len(meta) and np.array_equal(meta.row_id, np.arange(len(meta)))
    folds = list(split_checked(meta))
    banks, predictions, params, checks = {}, [], {}, []
    for f, logged in zip(folds, original['folds'], strict=True):
        for key in ('outer', 'fit', 'validation', 'test', 'purged_outer', 'purged_inner'):
            np.testing.assert_array_equal(getattr(f, key), logged[key])
        cols = active_columns(raw, f.outer)
        assert len(cols)-3 == logged['training_ap']
        idx = np.r_[f.outer, f.test]
        scan = fm.Scan.from_frame(raw.iloc[idx][cols+['FloorID','Model']], device)
        evidence = fm.evidence_matrix(scan, torch.arange(len(idx), device=device))
        seed = SEED + f.number - 1
        for variant in MODELS:
            pred, w, params[variant] = fit_variant(
                variant, evidence, scan.floor, len(f.outer), xy[f.outer],
                meta.point.to_numpy()[f.outer], seed)
            if pred.shape != (len(f.test), 2) or not np.isfinite(pred).all():
                raise ValueError('Nonfinite prediction or unexpected broadcasting')
            if variant == 'full':
                old = control.loc[f.test]
                assert old.fold.eq(f.number).all()
                delta = np.abs(pred - old[['pred_x','pred_y']].to_numpy()).max()
                # Compare against the precision actually saved by run_ilc.py.
                same = bool((pred.astype('f') == old[['pred_x','pred_y']].to_numpy().astype('f')).all())
                if same is False:
                    raise ValueError(f'Fold {f.number} does not reproduce the main run predictions '
                                     f'(max delta {delta:.7g} m). Run both stages with the same '
                                     'device and library versions.')
                checks.append(dict(fold=f.number, train=len(f.outer), test=len(f.test), seed=seed,
                                   wifi=len(cols)-3, same_float32=same, max_csv_delta_m=float(delta)))
                banks[f'train_{f.number}'] = f.outer
                banks[f'test_{f.number}'] = f.test
                banks[f'weights_{f.number}'] = w
            part = meta.iloc[f.test][['row_id','trace','point','x','y']].copy()
            part['fold'], part['model'] = f.number, variant
            part['pred_x'], part['pred_y'] = pred.T
            part['distance'] = np.linalg.norm(pred - xy[f.test], axis=1)
            predictions.append(part)
            print(f'fold {f.number}: {variant:18s} mean={part.distance.mean():.5f}', flush=True)
        del evidence
    frame = pd.concat(predictions, ignore_index=True)
    assert len(checks) == 5 and len(frame) == len(meta)*len(MODELS)
    assert not frame.duplicated(['row_id','model']).any()
    out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out/'oof_predictions.csv',index=False,float_format='%.17g')
    np.savez_compressed(out/'neighbors.npz', **banks)
    info = dict(seed=SEED, epochs=fm.EPOCHS, batch=fm.BATCH, lr=LR, optimizer='AdamW',
                device=str(device), torch=str(torch.__version__), models=MODELS, parameters=params,
                zeroed_indices=GROUPS, folds=checks, n_samples=len(meta),
                sha256={n:checksum(p) for n,p in {
                    'parent_manifest':RESULTS/'run_manifest.json','parent_oof':RESULTS/'oof_predictions.csv',
                    'runner':ROOT/'run_wimag_studies.py','oof':out/'oof_predictions.csv',
                    'weights':out/'neighbors.npz'}.items()})
    (out/'manifest.json').write_text(json.dumps(info, indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        choices=['cpu','cuda'])
    parser.add_argument('--train-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2,user_api='blas'):
        run(torch.device(args.device))
    if not args.train_only:
        from analyze_wimag_studies import analyze
        analyze(OUT)
