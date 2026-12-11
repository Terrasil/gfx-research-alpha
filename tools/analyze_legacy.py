#!/usr/bin/env python3
"""Summarize paired WPDT pipeline timings and HDR quality. Standard library only."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results/benchmark')
with (root/'timing_summary.csv').open() as f: timing=list(csv.DictReader(f))
with (root/'quality.csv').open() as f: quality=list(csv.DictReader(f))
base={(r['pair_id'],r['repeat']):float(r['median_ms']) for r in timing if r['method']=='wboit'}
ratios=defaultdict(list); ms=defaultdict(list); rmse=defaultdict(list); mae=defaultdict(list)
for r in timing:
    k=(r['method'],r['kernel']);t=float(r['median_ms']);ms[k].append(t)
    b=base.get((r['pair_id'],r['repeat']))
    if b and t>0:ratios[k].append(b/t)
for r in quality:
    k=(r['method'],r['kernel']);rmse[k].append(float(r['rmse']))
    try:
        a=float(r['alpha_mae'])
        if a==a:mae[k].append(a)
    except ValueError:pass
med=lambda xs:statistics.median(xs) if xs else float('nan')
with (root/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['method','kernel','timing_cases','median_gpu_ms','median_wboit_over_method','median_rgb_rmse','median_alpha_mae'])
    for k in sorted(ms):
        row=[*k,len(ms[k]),med(ms[k]),med(ratios[k]),med(rmse[k]),med(mae[k])];w.writerow(row);print(', '.join(map(str,row)))
print('Ratios >1 mean faster than paired WBOIT. Aggregate across mixed scenes; inspect individual cases and capacity overflow separately.')
