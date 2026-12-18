"""Fixed folds, extra initialization/batch-shuffle seeds. Keep the seed 42 headline intact."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ilc_data import RESULTS, ROOT, checksum
from ilc_baselines import planar_scores
from analyze_wimag_studies import write_table
from run_fusion import OUT, FULL, CONTROL, VARIANTS, train_fold, old

SEEDS = [42, 142, 242, 342, 442]


def check_seeds(snapshot, out, *, six=False):
    if six:
        from run_six import FULL as full_name, VARIANTS as variants, CONTROLS as controls, train_fold as fit
    else:
        full_name, variants, controls, fit = FULL, VARIANTS, [CONTROL], train_fold
    info = json.loads((out/'run_manifest.json').read_text(encoding='utf8'))
    for paths, root in [('snapshot',snapshot), ('code',ROOT), ('artifacts',out)]:
        for name, digest in info[paths].items():
            if checksum(root/name) != digest:
                raise ValueError('Changed input or code: '+name)
    assert info['seed'] == old.SEED == SEEDS[0]
    raw, meta = old.load_snapshot(snapshot)
    folds = old.checked_folds(raw, meta, info)
    xy = meta[['x', 'y']].values
    device = torch.device(info['device'])
    parent = pd.read_csv(out/'oof_predictions.csv', float_precision='round_trip')
    rows = []
    for seed in SEEDS:
        for f in folds:
            if seed == SEEDS[0]:
                block = parent[parent.fold==f.number].set_index('row_id')
                preds = {m:block[block.model==m].loc[f.test,['pred_x','pred_y']].values
                         for m in [*controls, *variants]}
            else:
                columns = old.active_columns(raw, f.outer)
                preds, _, _ = fit(raw, meta, xy, f, columns, device, base_seed=seed)
            for model, pred in preds.items():
                rows.append(pd.DataFrame(dict(seed=seed, fold=f.number, row_id=f.test, model=model,
                                              pred_x=pred[:,0], pred_y=pred[:,1])))
        print('Completed training seed', seed, flush=True)
    oof = pd.concat(rows, ignore_index=True)
    assert not oof.duplicated(['row_id','model','seed']).any()
    assert oof.groupby(['seed','model']).size().eq(len(meta)).all()
    assert np.isfinite(oof[['pred_x','pred_y']].values).all()
    oof.to_csv(out/'seed_predictions.csv',index=False,float_format='%.17g')
    records = []
    for (seed,model), g in oof.groupby(['seed','model'], sort=False):
        scores = []
        for _, f in g.groupby('fold'):
            scores.append(planar_scores(xy[f.row_id.values],f[['pred_x','pred_y']].values))
        dist = np.linalg.norm(xy[g.row_id.values]-g[['pred_x','pred_y']].values,axis=1)
        records.append(dict(seed=seed, model=model, **pd.DataFrame(scores).mean().to_dict(),
                            p90=np.quantile(dist,.9), over20=int((dist>20).sum())))
    table = pd.DataFrame(records)
    full = table[table.model==full_name].set_index('seed')
    cols = ['mae','rmse','r2','p90']
    for k in cols:
        table['delta_'+k] = table[k]-table.seed.map(full[k])
    table['full_mae_better'] = table.delta_mae>0
    table['full_all_four_better'] = (table.full_mae_better & (table.delta_rmse>0)
                                      & (table.delta_r2<0) & (table.delta_p90>0))
    write_table(out, 'seed_metrics', table)
    by = table.groupby('model',sort=False)
    summary = by[cols].mean().join(by.mae.std().rename('mae_sd')).join(
        by[['full_mae_better','full_all_four_better']].sum())
    write_table(out,'seed_summary',summary.reset_index())
    print(summary.round(5).to_string())
    (out/'seed_manifest.json').write_text(json.dumps(dict(seeds=SEEDS, fold_offset='fold - 1',
        source_manifest=checksum(out/'run_manifest.json'), code=checksum(Path(__file__)),
        predictions=checksum(out/'seed_predictions.csv')), indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, default=RESULTS)
    p.add_argument('--out', type=Path)
    p.add_argument('--six', action='store_true', help='Check the six-input experiment')
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2,user_api='blas'):
        check_seeds(args.snapshot,args.out or (ROOT/'results_six' if args.six else OUT),six=args.six)

