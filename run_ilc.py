"""One named, fixed floor. Predict at official waypoints in unseen walks and points."""
import argparse
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from ilc_data import ROOT, RESULTS, prepare, checksum
from ilc_baselines import (SEED, grouped_cv_splits, MODERN_PRESETS, planar_scores,
                           fit_modern, predict_modern, TrainConfig, as_tensor, train_mlp,
                           VanillaMLP, fit_svr)
from fingerprint_nca import Scan, EPOCHS, evidence_matrix, fit_predict

OUR = 'WiMag-NCA'
MODELS = ('MLP', 'RBF-SVR', 'ModernNCA', OUR)
ABLATIONS = {'No magnetic features':dict(use_magnet=False),
             'Fixed temperature':dict(adaptive=False), 'Planar MSE only':dict(mse_only=True)}
METRICS = ['mae','rmse','r2','within_2m','within_5m','within_10m']
MODERN_OPTIONS = ['high-dimensional-plr','raw-deep']
CFG = TrainConfig(epochs=60, patience=12, batch_size=128)
MIN_TRAIN_SEEN = 5


def split_checked(meta):
    """Purge reference rows reusing held-out XYs, not entire unrelated traces."""
    ids = np.arange(len(meta))
    tests = []
    for fold in grouped_cv_splits(meta.trace.to_numpy(),meta.point.to_numpy()):
        for tr,te in [(fold.outer,fold.test),(fold.fit,fold.validation)]:
            for key in ['point','trace']:
                assert not set(meta[key].iloc[tr]).intersection(meta[key].iloc[te])
        np.testing.assert_array_equal(np.sort(np.r_[fold.outer,fold.test,fold.purged_outer]),ids)
        np.testing.assert_array_equal(np.sort(np.r_[fold.fit,fold.validation,fold.purged_inner]),fold.outer)
        tests.extend(fold.test.tolist())
        yield fold
    np.testing.assert_array_equal(sorted(tests),ids)


def active_columns(frame, train):
    wifi = frame.iloc[train].filter(regex=r'^WAP\d+$')
    seen = (wifi > -110).sum(axis=0)
    return list(seen[seen >= MIN_TRAIN_SEEN].index) + ['GeoX','GeoY','GeoZ']


def arrays(raw,xy,train,query,cols):
    xs = StandardScaler().fit(raw.iloc[train][cols])
    ys = StandardScaler().fit(xy[train])
    return (xs.transform(raw.iloc[train][cols]).astype('float32'),ys.transform(xy[train]).astype('float32'),
            xs.transform(raw.iloc[query][cols]).astype('float32'),ys)


def baselines(raw, xy, f, inner, outer, device):
    x, y, v, yi = arrays(raw,xy,f.fit,f.validation,inner)
    vy = yi.transform(xy[f.validation]).astype('float32')
    rx, ry, test, youter = arrays(raw,xy,f.outer,f.test,outer)
    seed = SEED + f.number*100
    estimates = {m: np.zeros((len(test),2)) for m in MODELS[:-1]}
    choices = {}
    for j,axis in enumerate(['x','y']):
        selected = {}
        svr,selected['RBF-SVR'] = fit_svr(x,y[:,j],v,vy[:,j],rx,ry[:,j])
        estimates['RBF-SVR'][:,j] = svr.predict(test)
        _,n = train_mlp(lambda: VanillaMLP(len(inner)),x,y[:,j],CFG,device,seed,validation=(v,vy[:,j]))
        mlp,_ = train_mlp(lambda: VanillaMLP(len(outer)),rx,ry[:,j],CFG,device,seed,refit_epochs=n)
        selected['MLP'] = n
        mlp.eval()
        with torch.inference_mode():
            estimates['MLP'][:,j] = mlp(as_tensor(test,device)).cpu().numpy()
        opts = []
        for name in MODERN_OPTIONS:
            model,epochs = fit_modern((x,y[:,j]),len(inner),CFG,device,seed,
                                     validation=(v,vy[:,j]), options=MODERN_PRESETS[name])
            pred = predict_modern(model,as_tensor(v,device),as_tensor(x,device),as_tensor(y[:,j],device))
            err = float(np.mean((pred.cpu().numpy()-vy[:,j])**2))
            opts.append((err,name,epochs))
        _,name,epochs = min(opts)
        selected['ModernNCA'] = dict(name=name,epochs=epochs,inner_candidates=opts)
        model,_ = fit_modern((rx,ry[:,j]),len(outer),CFG,device,seed,
                            refit_epochs=epochs,options=MODERN_PRESETS[name])
        pred = predict_modern(model,as_tensor(test,device),as_tensor(rx,device),as_tensor(ry[:,j],device))
        estimates['ModernNCA'][:,j] = pred.cpu().numpy()
        choices[axis] = selected
    return {name:youter.inverse_transform(z) for name,z in estimates.items()}, choices


def wimag(raw, xy, meta, f, cols, device):
    idx = np.r_[f.outer,f.test]
    scan = Scan.from_frame(raw.iloc[idx][cols+['FloorID','Model']],device)
    ids = torch.arange(len(idx),device=device)
    evidence = evidence_matrix(scan,ids)
    train,test = ids[:len(f.outer)],ids[len(f.outer):]
    return {name: fit_predict(evidence,scan.floor,train,test,xy[f.outer],
                meta.point.to_numpy()[f.outer],SEED + f.number-1,**kw)
            for name,kw in {OUR:{},**ABLATIONS}.items()}


def evaluate(meta,xy,f,preds):
    rows, scores = [], []
    for name, pred in preds.items():
        truth = xy[f.test]
        distance = np.linalg.norm(truth-pred,axis=1)
        score = dict(model=name,fold=f.number,n=len(f.test),**planar_scores(truth,pred))
        for k in (2,5,10):
            score[f'within_{k}m'] = float((distance<=k).mean())
        scores.append(score)
        part = meta.iloc[f.test][['row_id','trace','point','anchor','x','y']].copy()
        part['fold'],part['model'] = f.number,name
        part['pred_x'],part['pred_y'],part['distance'] = pred[:,0],pred[:,1],distance
        rows.append(part)
        print(f"{f.number} {name:24} mean={score['mae']:.4f} rmse={score['rmse']:.4f} R2={score['r2']:.4f}",flush=True)
    return rows, scores


def load_features(offline):
    """The snapshot contains only numbered radio columns, never network names."""
    path = RESULTS / 'scan_features.npz'
    records = RESULTS / 'samples.csv'
    if not offline:
        raw, meta = prepare()
        np.savez_compressed(path, radio=raw.filter(regex=r'^WAP').to_numpy(dtype=np.float32),
                            field=raw[['GeoX', 'GeoY', 'GeoZ']].to_numpy(dtype=np.float64),
                            samples_hash=checksum(records))
        return raw, meta
    return load_snapshot(RESULTS)


def load_snapshot(directory):
    """Read a verified snapshot without redirecting any experiment outputs."""
    path = directory / 'scan_features.npz'
    records = directory / 'samples.csv'
    with np.load(path, allow_pickle=False) as snap:
        if snap['samples_hash'].item() != checksum(records):
            raise ValueError("Sample order or contents differ from the sensor snapshot.")
        meta = pd.read_csv(records, float_precision='round_trip')
        r = snap['radio']
        np.testing.assert_array_equal((r > -110).sum(axis=1), meta.ap_count)
        raw = pd.DataFrame(r, columns=[f'WAP{i:04d}' for i in range(r.shape[1])])
        raw[['GeoX','GeoY','GeoZ']] = snap['field']
        raw['FloorID'], raw['Model'] = -1, 'PBCM10'
        return raw, meta


def run(device, offline=False):
    raw,meta = load_features(offline)
    xy=meta[['x','y']].to_numpy()
    splits=list(split_checked(meta))
    rows,scores,runs = [],[],[]
    for f in splits:
        inner,outer = active_columns(raw,f.fit),active_columns(raw,f.outer)
        predictions, selections=baselines(raw,xy,f,inner,outer,device)
        predictions.update(wimag(raw,xy,meta,f,outer,device))
        part,metrics=evaluate(meta,xy,f,predictions)
        rows.extend(part)
        scores.extend(metrics)
        runs.append(dict(fold=f.number,choice=selections,training_ap=len(outer)-3,inner_ap=len(inner)-3,
                         **{k:v.tolist() for k,v in asdict(f).items() if k!='number'}))
    oof,detail=pd.concat(rows,ignore_index=True),pd.DataFrame(scores)
    assert not oof.duplicated(['row_id','model']).any()
    assert oof.groupby('model').size().eq(len(meta)).all()
    assert np.isfinite(oof.select_dtypes('number').values).all()
    summary = detail.groupby('model')[METRICS].agg(['mean','std'])
    summary.columns=['_'.join(k) for k in summary.columns]
    for k in (2,5,10):
        summary[f'hits_{k}m'] = oof.distance.le(k).groupby(oof.model).sum()
    summary['pooled_mae']=oof.groupby('model').distance.mean()
    summary['p90']=oof.groupby('model').distance.quantile(.9)
    for name,table in [('main_results',summary.loc[list(MODELS)].reset_index()),
                       ('ablation_results',summary.loc[[*ABLATIONS,OUR]].reset_index()),
                       ('fold_metrics',detail),('oof_predictions',oof)]:
        table.to_csv(RESULTS/(name+'.csv'),index=False,float_format='%.12g')
    manifest = {'seed':SEED,'folds':runs,'models':MODELS,'ablations':ABLATIONS,'device':str(device),
                'baseline_config':asdict(CFG),'wifi_min_occurrence':MIN_TRAIN_SEEN,'WiMag_epochs':EPOCHS,
                'torch':str(torch.__version__),'modern':{n:MODERN_PRESETS[n] for n in MODERN_OPTIONS},
                'sha256':{n:checksum(ROOT/n) for n in ('run_ilc.py','ilc_data.py','ilc_sha256.json',
                          'ilc_baselines.py','fingerprint_nca.py','third_party/talent_modernnca/official_model.py',
                          'third_party/talent_modernnca/embeddings.py','results_wimag_ilc/samples.csv',
                          'results_wimag_ilc/scan_features.npz')}}
    (RESULTS/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(summary[['mae_mean','rmse_mean','r2_mean','hits_2m','hits_5m','hits_10m','p90']].round(4).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--offline', action='store_true', help='Reuse the numbered sensor matrix generated by a previous run')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2,user_api='blas'):
        run(torch.device(args.device), offline=args.offline)
