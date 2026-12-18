"""Seven-channel WiMag-NCA. Refit all baselines and ablations on the same route folds."""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import fingerprint_nca as fm
from ilc_data import ROOT, RESULTS, checksum
from run_ilc import (CFG, MIN_TRAIN_SEEN, SEED, active_columns, baselines, evaluate,
                     load_snapshot, split_checked)

OUT = ROOT / 'results_wimag7'
FULL = 'WiMag-NCA-7'
MAIN = ['MLP', 'RBF-SVR', 'ModernNCA', FULL]
CHANNELS = ['common_ap', 'strong', 'strong_squared', 'same_phone',
            'mag_vector', 'mag_horizontal', 'mag_vertical']
# Preserve the original feature masking protocol *only* for the two remaining
# Wi-Fi groups. Seven-channel models never construct the four difference features.
MASKS = {'drop_common': [0], 'drop_strong': [1, 2]}
VARIANTS = {FULL: {}, 'drop_common': {}, 'drop_strong': {},
            'no_magnetic': {'use_magnet': False}, 'fixed_beta': {'adaptive': False},
            'planar_mse': {'mse_only': True}, 'linear': {'linear': True}}
LEGACY = ['original_11', 'masked_11']


def variant_inputs(features, name):
    if features.shape[-1] != len(CHANNELS) or name not in VARIANTS:
        raise ValueError('Unknown seven-channel variant or wrong input width')
    if name not in MASKS:
        return features
    x = features.clone()
    x[..., MASKS[name]] = 0
    return x


def model_info():
    specs = {}
    for name, opts in VARIANTS.items():
        dim = len(CHANNELS) if opts.get('use_magnet', True) else len(CHANNELS) - 3
        net = fm.make_matcher(dim, opts.get('adaptive', True), opts.get('linear', False), 'cpu')
        specs[name] = dict(width=dim, parameters=sum(p.numel() for p in net.parameters()),
                           masked=MASKS.get(name, []), **opts)
    assert specs[FULL]['parameters'] == 289
    return specs


def checked_folds(raw, meta, recorded):
    if (len(meta), meta.trace.nunique(), meta.point.nunique()) != (957, 159, 364):
        raise ValueError('Unexpected site1/B1 cohort')
    np.testing.assert_array_equal(meta.row_id.to_numpy(), np.arange(len(meta)))
    folds = list(split_checked(meta))
    if recorded['seed'] != SEED or len(folds) != len(recorded['folds']) or len(folds) != 5:
        raise ValueError('Mismatch in seed or fold count')
    for f, prior in zip(folds, recorded['folds'], strict=True):
        if f.number != prior['fold']:
            raise ValueError('Unexpected fold order')
        for key, val in vars(f).items():
            if key != 'number':
                np.testing.assert_array_equal(val, prior[key])
        for idx, key in [(f.outer, 'training_ap'), (f.fit, 'inner_ap')]:
            assert len(active_columns(raw, idx)) - 3 == prior[key]
    return folds


def fit_fold(raw, meta, xy, f, cols, device, controls):
    ids = np.r_[f.outer, f.test]
    n = len(f.outer)
    scan = fm.Scan.from_frame(raw.iloc[ids][cols + ['FloorID', 'Model']], device)
    batch = torch.arange(len(ids), device=device)
    x = fm.evidence_matrix(scan, batch, compact=True)
    assert x.shape == (len(ids), len(ids), len(CHANNELS))
    args = (scan.floor, batch[:n], batch[n:], xy[f.outer],
            meta.point.to_numpy()[f.outer], SEED + f.number - 1)
    predictions = {}
    for name, opts in VARIANTS.items():
        inp = variant_inputs(x, name)
        if name == FULL:
            predictions[name], weights = fm.fit_predict(inp, *args, return_weights=True)
        else:
            predictions[name] = fm.fit_predict(inp, *args, **opts)
    # Optional reference runs use separate 11-wide tensors and fresh models.
    if controls:
        legacy = fm.evidence_matrix(scan, batch)
        torch.testing.assert_close(x, legacy[..., [0, 1, 2, 7, 8, 9, 10]], rtol=0, atol=0)
        predictions[LEGACY[0]] = fm.fit_predict(legacy, *args)
        legacy[..., 3:7] = 0.
        predictions[LEGACY[1]] = fm.fit_predict(legacy, *args)
    if any(p.shape != (len(f.test), 2) or not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Nonfinite predictions or inconsistent coordinate shape')
    return predictions, weights


def run(snapshot, device, out=OUT, controls=True):
    def train_fold(*args):
        predictions, weights = fit_fold(*args, controls)
        return predictions, weights, {}
    plan = dict(channels=CHANNELS, variants=model_info(), controls=LEGACY if controls else [])
    return run_matched(snapshot, device, out, plan, train_fold)


def run_matched(snapshot, device, out, plan, train_fold, extra_sources=()):
    """One split, baseline training, and output protocol for both seven-input studies."""
    out.mkdir(parents=True, exist_ok=True)
    parent = snapshot / 'run_manifest.json'
    previous = json.loads(parent.read_text(encoding='utf8'))
    hashes = {name: checksum(snapshot / name) for name in ('samples.csv', 'scan_features.npz')}
    for name, digest in hashes.items():
        if digest != previous['sha256']['results_wimag_ilc/' + name]:
            raise ValueError('Input file changed: ' + name)
    assert previous['wifi_min_occurrence'] == MIN_TRAIN_SEEN
    assert previous['baseline_config'] == asdict(CFG)
    assert previous['WiMag_epochs'] == fm.EPOCHS
    raw, meta = load_snapshot(snapshot)
    xy = meta[['x', 'y']].to_numpy()
    folds = checked_folds(raw, meta, previous)
    info = dict(folds=[], seed=SEED, device=str(device), torch=str(torch.__version__),
                **plan,
                optimizer='AdamW', lr=0.025, batch=fm.BATCH, epochs=fm.EPOCHS,
                baseline_config=asdict(CFG), min_ap_count=MIN_TRAIN_SEEN,
                snapshot=hashes, source_manifest=checksum(parent),
                code={p:checksum(ROOT/p) for p in ['run_wimag7.py', 'run_ilc.py', 'ilc_data.py',
                      'ilc_baselines.py', 'fingerprint_nca.py', 'third_party/talent_modernnca/official_model.py',
                      'third_party/talent_modernnca/embeddings.py', *extra_sources]})
    rows, banks = [], {}
    print('Checked 957 rows and all route, point, inner and outer splits against the parent manifest.', flush=True)
    for f in folds:
        print(f'Fold {f.number}: refitting three baselines and all variants', flush=True)
        inner, outer = active_columns(raw, f.fit), active_columns(raw, f.outer)
        preds, choices = baselines(raw, xy, f, inner, outer, device)
        ours, weights, diagnostics = train_fold(raw, meta, xy, f, outer, device)
        assert set(ours) == set(plan['variants']) | set(plan['controls'])
        preds.update(ours)
        part, _ = evaluate(meta, xy, f, preds)
        rows.extend(part)
        banks[f'train_{f.number}'] = f.outer
        banks[f'test_{f.number}'] = f.test
        banks[f'weights_{f.number}'] = weights
        info['folds'].append(dict(fold=f.number, choice=choices, training_ap=len(outer)-3, **diagnostics,
                                  inner_ap=len(inner)-3, seed=SEED+f.number-1,
                                  **{k:v.tolist() for k,v in vars(f).items() if k!='number'}))
    oof = pd.concat(rows, ignore_index=True)
    assert not oof.duplicated(['model','row_id']).any()
    assert oof.groupby('model').size().eq(len(meta)).all()
    assert np.isfinite(oof.select_dtypes('number').to_numpy()).all()
    oof.to_csv(out/'oof_predictions.csv', index=False, float_format='%.17g')
    np.savez_compressed(out/'neighbors.npz', **banks)
    info['artifacts'] = {p:checksum(out/p) for p in ('oof_predictions.csv','neighbors.npz')}
    (out/'run_manifest.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    print('Saved predictions and neighbors:', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-legacy', action='store_true', help='Do not refit either 11-wide control')
    parser.add_argument('--train-only', action='store_true')
    a = parser.parse_args()
    if a.out.resolve() in (a.snapshot.resolve(), RESULTS.resolve(), (ROOT/'results_wimag_studies').resolve()):
        parser.error('Use an output directory separate from the reference runs')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2, user_api='blas'):
        run(a.snapshot, torch.device(a.device), a.out, not a.skip_legacy)
    if not a.train_only:
        from analyze_wimag7 import analyze
        analyze(a.out)

