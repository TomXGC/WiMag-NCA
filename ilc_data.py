"""Indoor Location Competition 2.0. Work with the official site1/B1 release only."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data/ilc/site1/B1'
RESULTS = ROOT/'results_wimag_ilc'
VERSION = '8ab177cd7be2700442714b7d13fa452bedc685f5'
REPO = 'location-competition/indoor-location-competition-20'
SOURCE = f'https://github.com/{REPO}/tree/{VERSION}/data/site1/B1'
WIFI_WINDOW_MS, MAG_WINDOW_MS, FRESH_MS = 2000, 250, 3000
MIN_AP = 3


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_inputs():
    """Check every input, requesting only missing files. No Kaggle login required."""
    rows = json.loads((ROOT/'ilc_sha256.json').read_text(encoding='utf-8'))
    def get(item):
        name, expected = item
        local = DATA/name
        if not local.exists():
            local.parent.mkdir(exist_ok=True, parents=True)
            for i in range(4):
                try:
                    url = f'https://raw.githubusercontent.com/{REPO}/{VERSION}/data/site1/B1/{name}'
                    with urlopen(url, timeout=50) as stream:
                        blob = stream.read()
                    if hashlib.sha256(blob).hexdigest() != expected:
                        raise ValueError('Hash mismatch: ' + name)
                    local.write_bytes(blob)
                    break
                except OSError:
                    if i == 3:
                        raise
                    time.sleep(2**i)
        if checksum(local) != expected:
            raise ValueError(f'Unexpected input: {name}')
        return local
    with ThreadPoolExecutor(max_workers=5) as workers:
        paths = list(workers.map(get, rows.items()))
    return sorted(p for p in paths if p.suffix == '.txt')


def parse_trace(file):
    anchors, mag, scans, headers = [], [], defaultdict(dict), {}
    for line in file.read_text(encoding='utf-8-sig').splitlines():
        v = line.split('\t')
        if len(v) < 2:
            continue
        if v[0].startswith('#'):
            headers.update(s.split(':', 1) for s in v[1:] if ':' in s)
        elif v[1] == 'TYPE_WAYPOINT':
            anchors.append((int(v[0]), float(v[2]), float(v[3])))
        elif v[1] == 'TYPE_MAGNETIC_FIELD':
            mag.append((int(v[0]), *map(float, v[2:5])))
        elif v[1] == 'TYPE_WIFI':
            t, key, level, seen = int(v[0]), v[-4], int(v[-3]), int(v[-1])
            ap = scans[t]  # retain empty scans for the rejection log
            if 0 <= t - seen <= FRESH_MS and -110 < level < 0:
                ap[key] = max(ap.get(key, -110), level)
    assert headers['SiteName'] == '杭州西溪银泰城' and headers['FloorName'] == 'B1'
    assert (headers['Brand'], headers['Model']) == ('OPPO', 'PBCM10')
    mt = np.asarray(mag, dtype=float).reshape(-1, 4)
    candidates, log = [], []
    for k, (t, x, y) in enumerate(anchors):
        audit = dict(trace=file.stem, anchor=k, timestamp=t, x=x, y=y, status='no_wifi')
        log.append(audit)
        if not scans:
            continue
        s = min(scans, key=lambda key: (abs(t - key), key))
        delta = abs(t-s)
        audit.update(offset_ms=delta, scan_ms=s, ap_count=len(scans[s]))
        if delta > WIFI_WINDOW_MS:
            audit.update(status='wifi_time')
            continue
        if len(scans[s]) < MIN_AP:
            audit.update(status='few_fresh_aps')
            continue
        aligned = mt[np.abs(mt[:, 0]-t) <= MAG_WINDOW_MS, 1:]
        if not len(aligned) or not np.isfinite(aligned).all():
            audit.update(status='no_magnet')
            continue
        candidates.append((delta, k, s, aligned.mean(axis=0)))
    assigned, result = set(), []
    for delta, k, s, magnetic in sorted(candidates, key=lambda a: a[:2]):
        if s in assigned:
            log[k]['status'] = 'scan_reused'
            continue
        assigned.add(s)
        log[k]['status'] = 'kept'
        result.append((log[k], scans[s], magnetic))
    return sorted(result, key=lambda a: a[0]['anchor']), log


def prepare():
    RESULTS.mkdir(exist_ok=True)
    paths = ensure_inputs()
    assert len(paths) == 160
    raw, decisions = [], []
    for path in paths:
        keep, audit = parse_trace(path)
        raw.extend(keep)
        decisions.extend(audit)
    meta = pd.DataFrame([v[0] for v in raw])
    meta.insert(0, 'row_id', range(len(meta)))
    meta['point'] = meta.groupby(['x', 'y'], sort=True).ngroup()
    # Only the names of columns are shared. The active radio vocabulary is selected
    # separately per training split below. No BSSID or SSID is written to results.
    radios = sorted({key for _, scan, _ in raw for key in scan})
    r = pd.DataFrame.from_records([v[1] for v in raw], columns=radios).fillna(-110).astype('float32')
    r.columns = [f'WAP{i:04d}' for i in range(len(radios))]
    r[['GeoX','GeoY','GeoZ']] = np.stack([v[2] for v in raw])
    r['FloorID'], r['Model'] = -1, 'PBCM10'
    assert not meta.duplicated(['trace','scan_ms']).any()
    assert not r.duplicated().any() and np.isfinite(r.iloc[:, :-1]).all().all()
    counts = dict(sorted(Counter(v['status'] for v in decisions).items()))
    out = dict(source=SOURCE, site='杭州西溪银泰城', floor='B1', raw_paths=len(paths),
               raw_waypoints=len(decisions), raw_positions=len(set((v['x'],v['y']) for v in decisions)),
               decisions=counts, traces=meta.trace.nunique(), positions=meta.point.nunique(),
               wifi_channels=len(radios), median_ap=float(meta.ap_count.median()),
               median_offset_ms=float(meta.offset_ms.median()), p95_ms=float(meta.offset_ms.quantile(.95)),
               matching_ms=WIFI_WINDOW_MS, mag_half_window_ms=MAG_WINDOW_MS,
               cache_max_ms=FRESH_MS, minimum_ap=MIN_AP)
    (RESULTS/'selection.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    with (RESULTS/'selection_log.csv').open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh,fieldnames=list(meta.columns[1:-1]))
        writer.writeheader()
        writer.writerows(decisions)
    meta.to_csv(RESULTS/'samples.csv',index=False)
    print(out,flush=True)
    return r,meta


if __name__ == '__main__':
    prepare()
