"""Recompute all three WiMag-NCA diagnostics from predictions and weights, no training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from ilc_data import ROOT, RESULTS, checksum

OUT = ROOT/'results_wimag_studies'


def write_table(directory, name, table):
    table.to_csv(directory/(name+'.csv'), index=False, float_format='%.15g')


def summarize(oof, models, directory):
    rows = []
    for (model, fold), part in oof.groupby(['model', 'fold'], sort=False):
        pos = part[['x','y']].values
        pred = part[['pred_x','pred_y']].values
        d = np.linalg.norm(pred-pos, axis=1)
        np.testing.assert_allclose(d, part.distance, atol=1e-10, rtol=0.)
        row = dict(model=model, fold=fold, n=len(part), mae=d.mean(),
                   rmse=np.sqrt(np.mean(d**2)), p90=np.quantile(d, .9),
                   r2=r2_score(pos, pred, multioutput='variance_weighted', force_finite=False))
        row.update({f'within_{k}m': (d <= k).mean() for k in (2, 5, 10)})
        rows.append(row)
    fold = pd.DataFrame(rows)
    assert len(fold)==5*len(models) and np.isfinite(fold.select_dtypes('number')).all().all()
    for metric in ['mae', 'rmse', 'p90']:
        ref = fold[fold.model=='full'].set_index('fold')[metric]
        fold['delta_'+metric] = fold[metric] - fold.fold.map(ref)
    write_table(directory, 'fold_metrics', fold)
    metrics = ['mae','rmse','r2','within_2m','within_5m','within_10m']
    by_model = fold.groupby('model')
    summary = by_model[metrics].agg(['mean','std'])
    summary.columns = ['_'.join(k) for k in summary.columns]
    # Baseline convention: equal fold weighting for mean/RMSE and pooled 90th percentile.
    pooled = oof.groupby('model').distance
    summary['pooled_mae'] = pooled.mean()
    summary['p90'] = pooled.quantile(.9)
    for k in (2,5,10):
        summary[f'hits_{k}m'] = oof.distance.le(k).groupby(oof.model).sum()
    for metric in ('mae_mean','rmse_mean','p90'):
        summary['delta_'+metric] = summary[metric] - summary.loc['full',metric]
    summary['folds_lower_mae_than_full'] = by_model.delta_mae.apply(lambda z: (z<0).sum())
    summary = summary.loc[models].reset_index()
    write_table(directory, 'summary', summary)
    write_table(directory, 'feature_ablation', summary[summary.model!='linear'])
    write_table(directory, 'scoring_comparison', summary[summary.model.isin(['full','linear'])])
    print(summary[['model','mae_mean','mae_std','rmse_mean','p90','r2_mean']].round(5).to_string(index=False))


def spatial_spread(weights, reference_xy, predictions):
    """Test labels are deliberately not arguments of this function."""
    w = np.asarray(weights, dtype=np.float64)
    ref = np.asarray(reference_xy, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    if ref.shape != (w.shape[1],2) or p.shape != (w.shape[0],2):
        raise ValueError('Unexpected coordinates or neighborhood dimensions')
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Weights must be finite and nonnegative')
    np.testing.assert_allclose(w.sum(1), 1., rtol=0, atol=1e-6)
    # Original CUDA prediction uses float32 dot products; preserve those centers.
    np.testing.assert_allclose(w @ ref, p, rtol=3e-6, atol=1e-4)
    delta = ref[None,:,:]-p[:,None,:]
    return np.sqrt(np.sum(w * np.square(delta).sum(axis=2),axis=1))


def reliability(full, directory, *, samples=None, reported=None):
    # Use only reference positions + predictions to construct U, then attach test errors.
    if samples is None:
        samples = pd.read_csv(RESULTS/'samples.csv',float_precision='round_trip').set_index('row_id')
    if reported is None:
        reported = json.loads((RESULTS/'run_manifest.json').read_text(encoding='utf8'))
    result = full.set_index('row_id', verify_integrity=True).sort_index().copy()
    assert np.array_equal(result.index, samples.index)
    with np.load(directory/'neighbors.npz',allow_pickle=False) as bank:
        for f in reported['folds']:
            k = f['fold']
            train,test,w = [bank[f'{field}_{k}'] for field in ('train','test','weights')]
            np.testing.assert_array_equal(train, f['outer'])
            np.testing.assert_array_equal(test, f['test'])
            assert result.loc[test,'fold'].eq(k).all()
            assert w.shape==(len(test),len(train))
            for key in ['trace','point']:
                assert not set(samples.loc[train,key]) & set(samples.loc[test,key])
            result.loc[test,'u'] = spatial_spread(w, samples.loc[train,['x','y']].values,
                                                 result.loc[test,['pred_x','pred_y']].values)
    assert np.isfinite(result.u).all()
    result['quartile'], edges = pd.qcut(result.u, 4, labels=False, retbins=True)
    result['quartile'] += 1
    result['over20'] = result.distance.gt(20)
    result = result.drop(columns='model').reset_index()
    write_table(directory, 'reliability', result)
    rows = []
    for q, group in result.groupby('quartile'):
        d = group.distance
        rows.append(dict(quartile=q, n=len(d), u_lower=edges[q-1], u_upper=edges[q],
                         mae=d.mean(), p90=d.quantile(.90), over20_count=int((d>20).sum()),
                         over20_rate=(d>20).mean()))
    quartiles = pd.DataFrame(rows)
    write_table(directory,'quartiles',quartiles)
    corr = pd.DataFrame([dict(scope=name, n=len(g),
                              spearman=spearmanr(g.u, g.distance).statistic)
                         for name, g in [('all',result)]+[(f'fold_{k}',g) for k,g in result.groupby('fold')]])
    write_table(directory,'correlations',corr)
    print(corr.round(5).to_string(index=False))
    print(quartiles.round(5).to_string(index=False))


def analyze(directory=OUT, figures=True):
    directory=Path(directory)
    info=json.loads((directory/'manifest.json').read_text(encoding='utf8'))
    for label,path in [('oof',directory/'oof_predictions.csv'),('weights',directory/'neighbors.npz'),
                       ('parent_manifest',RESULTS/'run_manifest.json'),('parent_oof',RESULTS/'oof_predictions.csv')]:
        if checksum(path)!=info['sha256'][label]:
            raise ValueError('Inconsistent input '+str(path))
    raw = pd.read_csv(directory/'oof_predictions.csv',float_precision='round_trip')
    assert not raw.duplicated(['row_id','model']).any()
    assert raw.groupby('model').size().eq(info['n_samples']).all()
    summarize(raw,info['models'],directory)
    reliability(raw[raw.model.eq('full')],directory)
    if figures:
        from wimag_reliability_plot import plot_reliability
        from wimag_comparison_plot import plot_comparisons
        plot_reliability(directory)
        plot_comparisons(directory)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-figures', action='store_true')
    analyze(figures=not parser.parse_args().no_figures)
