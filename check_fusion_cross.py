"""Exploratory 2x2 check: shared-hotspot channel on/off crossed with magnetic on/off."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch

import fingerprint_nca as fm
from ilc_data import RESULTS, ROOT, checksum
from ilc_baselines import planar_scores
from analyze_wimag_studies import write_table
from run_fusion import OUT, FULL, old


def crossed(snapshot, out):
    info = json.loads((out/'run_manifest.json').read_text(encoding='utf8'))
    seeds = json.loads((out/'seed_manifest.json').read_text(encoding='utf8'))
    assert checksum(out/'run_manifest.json') == seeds['source_manifest']
    assert checksum(out/'seed_predictions.csv') == seeds['predictions']
    for paths, root in [('snapshot',snapshot), ('code',ROOT)]:
        for name, digest in info[paths].items():
            assert checksum(root/name)==digest
    predictions = pd.read_csv(out/'seed_predictions.csv', float_precision='round_trip')
    raw, meta = old.load_snapshot(snapshot)
    folds = old.checked_folds(raw, meta, info)
    xy = meta[['x','y']].values
    device = torch.device(info['device'])
    extra = []
    for f in folds:
        idx = np.r_[f.outer, f.test]
        cols = old.active_columns(raw, f.outer)
        scan = fm.Scan.from_frame(raw.iloc[idx][cols+['FloorID','Model']],device)
        ids = torch.arange(len(idx),device=device)
        x = old.variant_inputs(fm.evidence_matrix(scan,ids,compact=True),'drop_common')
        n = len(f.outer)
        for seed in seeds['seeds']:
            pred = fm.fit_predict(x,scan.floor,ids[:n],ids[n:],xy[f.outer],
                                  meta.point.values[f.outer],seed+f.number-1,use_magnet=False)
            extra.append(pd.DataFrame(dict(seed=seed,fold=f.number,row_id=f.test,model='no_common_or_mag',
                                           pred_x=pred[:,0],pred_y=pred[:,1])))
    both = pd.concat(extra,ignore_index=True)
    both.to_csv(out/'cross_predictions.csv', index=False, float_format='%.17g')
    data = pd.concat([predictions,both],ignore_index=True)
    records = []
    for seed in seeds['seeds']:
        for common, with_mag, without in [(True,FULL,'no_magnetic'),(False,'drop_common','no_common_or_mag')]:
            row = dict(seed=seed, common=common)
            for prefix, model in [('on',with_mag), ('off',without)]:
                g = data[(data.seed==seed)&(data.model==model)].set_index('row_id',verify_integrity=True)
                assert sorted(g.index)==list(range(len(meta)))
                z = g[['pred_x','pred_y']]
                assert np.isfinite(z.values).all()
                metrics = []
                for f in folds:
                    assert g.loc[f.test,'fold'].eq(f.number).all()
                    metrics.append(planar_scores(xy[f.test],z.loc[f.test].values))
                m = pd.DataFrame(metrics).mean().to_dict()
                m['p90'] = np.quantile(np.linalg.norm(xy[g.index]-z.values,axis=1),.9)
                for k,v in m.items():
                    row[f'{k}_{prefix}'] = v
            row['mae_gain_m'] = row['mae_off']-row['mae_on']
            row['p90_gain_m'] = row['p90_off']-row['p90_on']
            records.append(row)
    table = pd.DataFrame(records)
    write_table(out,'crossed_controls',table)
    print(table.round(5).to_string(index=False))
    (out/'cross_manifest.json').write_text(json.dumps(dict(
        source=checksum(out/'seed_manifest.json'), code=checksum(Path(__file__)),
        predictions=checksum(out/'cross_predictions.csv'), table=checksum(out/'crossed_controls.csv')
    ),indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,default=RESULTS)
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    crossed(a.snapshot,a.out)

