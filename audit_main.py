"""Audit the outputs of a local run. The historical case is hardware-dependent."""
import os
import json

import numpy as np
import pandas as pd
import pytest

from ilc_data import RESULTS, ROOT, checksum

MODELS = ['MLP', 'RBF-SVR', 'ModernNCA', 'WiMag-NCA']
VARIANTS = ['No magnetic features', 'Fixed temperature', 'Planar MSE only']
THRESHOLDS = (2, 5, 10)


def read(name):
    return pd.read_csv(RESULTS / (name + '.csv'))


@pytest.fixture(scope='module')
def manifest():
    return json.loads((RESULTS / 'run_manifest.json').read_text(encoding='utf-8'))


def test_run_identity(manifest):
    assert manifest['seed'] == 42 and manifest['models'] == MODELS
    assert set(manifest['ablations']) == set(VARIANTS)
    for name, digest in manifest['sha256'].items():
        assert checksum(ROOT / name) == digest, name


def test_screening():
    info = json.loads((RESULTS / 'selection.json').read_text(encoding='utf-8'))
    log, samples = read('selection_log'), read('samples')
    assert (len(log), log.trace.nunique(), len(samples)) == (1034, 160, 957)
    assert log.status.value_counts().to_dict() == info['decisions'] == {
        'no_wifi': 3, 'wifi_time': 16, 'few_fresh_aps': 14, 'scan_reused': 44, 'kept': 957}
    assert (samples.trace.nunique(), samples.point.nunique()) == (159, 364)
    pd.testing.assert_frame_equal(log[log.status == 'kept'].reset_index(drop=True),
                                  samples[log.columns], check_dtype=False)
    assert np.array_equal(samples.row_id, samples.index)
    assert (samples.timestamp - samples.scan_ms).abs().equals(samples.offset_ms)
    assert samples.offset_ms.max() <= 2000 and samples.ap_count.min() >= 3
    # Resolve competing waypoints for a scan by time distance, then anchor index.
    valid = log[(log.offset_ms <= 2000) & (log.ap_count >= 3)]
    duplicate = valid.sort_values(['offset_ms', 'anchor']).duplicated(['trace', 'scan_ms'])
    assert duplicate.equals(log.loc[duplicate.index, 'status'].eq('scan_reused'))


def test_folds_and_oof_rows(manifest):
    samples, pred = read('samples'), read('oof_predictions')
    assert len(manifest['folds']) == 5
    assert samples[['x', 'y', 'point']].drop_duplicates().shape[0] == 364
    assert len(samples[['x', 'y']].drop_duplicates()) == 364
    counts = np.zeros(len(samples), dtype=int)
    for number, f in enumerate(manifest['folds'], start=1):
        assert f['fold'] == number
        counts[f['test']] += 1
        for pool, train, held, purged in [
                (samples.index, 'outer', 'test', 'purged_outer'),
                (f['outer'], 'fit', 'validation', 'purged_inner')]:
            assert sorted(f[train] + f[held] + f[purged]) == sorted(pool)
            query = samples.iloc[f[held]]
            assert not samples.trace.iloc[f[train] + f[purged]].isin(query.trace).any()
            assert not samples.point.iloc[f[train]].isin(query.point).any()
            assert samples.point.iloc[f[purged]].isin(query.point).all()
        block = pred[pred.fold == number]
        assert set(block.model) == set(MODELS + VARIANTS)
        keys = ['row_id', 'trace', 'point', 'anchor', 'x', 'y']
        expected = samples.iloc[sorted(f['test'])][keys].reset_index(drop=True)
        for _, rows in block.groupby('model'):
            pd.testing.assert_frame_equal(rows[keys].sort_values('row_id').reset_index(drop=True), expected)
    assert (counts == 1).all() and len(pred) == 957 * 7


def test_metrics_from_coordinates():
    p = read('oof_predictions')
    assert np.isfinite(p.select_dtypes('number')).all().all()
    distances = np.hypot(p.pred_x - p.x, p.pred_y - p.y)
    np.testing.assert_allclose(distances, p.distance, atol=2e-9, rtol=0)
    p['distance'] = distances
    detail = read('fold_metrics').set_index(['model', 'fold'], verify_integrity=True)
    assert len(detail) == 35
    for key, rows in p.groupby(['model', 'fold']):
        d = rows.distance
        xy = rows[['x', 'y']].to_numpy()
        r2 = 1 - d.pow(2).sum() / np.square(xy - xy.mean(axis=0)).sum()
        values = dict(n=len(rows), mae=d.mean(), rmse=np.sqrt(d.pow(2).mean()), r2=r2)
        values.update({f'within_{k}m': (d <= k).mean() for k in THRESHOLDS})
        np.testing.assert_allclose(detail.loc[key, list(values)], list(values.values()), atol=1e-9)
    for file, models in [('main_results', MODELS), ('ablation_results', VARIANTS + [MODELS[-1]])]:
        table = read(file).set_index('model')
        assert table.index.tolist() == models
        for model in models:
            d = p.loc[p.model == model, 'distance']
            folds = detail.loc[model].drop(columns='n')
            values = {'pooled_mae': d.mean(), 'p90': d.quantile(.90)}
            values.update({f'hits_{k}m': (d <= k).sum() for k in THRESHOLDS})
            for metric in folds:
                values[metric + '_mean'] = folds[metric].mean()
                values[metric + '_std'] = folds[metric].std(ddof=1)
            np.testing.assert_allclose(table.loc[model, list(values)], list(values.values()), atol=1e-9)


@pytest.mark.skipif(
    os.getenv("WIMAG_CHECK_EXACT_CASE") != "1",
    reason="Exact historical CUDA case. Set WIMAG_CHECK_EXACT_CASE=1 to compare.",
)
def test_report_case_and_reference_coverage(manifest):
    """Reproduce the post-hoc illustration and groups, never used for fitting."""
    errors = read('oof_predictions').pivot(index='row_id', columns='model', values='distance')[MODELS]
    missed = errors[MODELS[:3]].gt(10).all(axis=1)
    eligible = missed & errors['WiMag-NCA'].le(10)
    assert (missed.sum(), eligible.sum()) == (423, 63)
    typicality = errors.rank(pct=True).sub(.5).abs().sum(axis=1)
    assert typicality[eligible].idxmin() == 739
    np.testing.assert_allclose(errors.loc[739], [13.30, 19.51, 13.37, 9.42], atol=.005)
    xy = read('samples')[['x', 'y']].to_numpy()
    nearest = np.full(len(xy), np.nan)
    for f in manifest['folds']:
        delta = xy[f['test'], None, :] - xy[f['outer']]
        nearest[f['test']] = np.linalg.norm(delta, axis=2).min(axis=1)
    assert np.isfinite(nearest).all() and nearest.min() > 0
    grouped = errors['WiMag-NCA'].groupby(np.digitize(nearest, [5, 10], right=True))
    assert grouped.size().tolist() == [339, 346, 272]
    np.testing.assert_allclose(grouped.mean(), [7.47, 13.27, 19.42], atol=.005)
