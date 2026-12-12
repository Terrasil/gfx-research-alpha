#!/usr/bin/env python3
"""Publication analysis: paired scene/repeat comparisons; no invented hardware data.
Usage: python tools/analyze_pattern.py results/my-run [--allow-partial]
Uses only the standard library. Run separately for each physical GPU.
"""
import argparse,csv,math,random,statistics as st
from collections import defaultdict,Counter
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--allow-partial',action='store_true');args=p.parse_args();root=args.root

def read(name):
    with (root/name).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows,fields):
    with (root/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def key(r):return (r['pair_id'],r['method'],int(r['kernel']),int(r.get('ablation',0)))
def trial(r):return (*key(r),int(r['repeat']))
def med(values):return st.median(values) if values else float('nan')
def numeric(r,k):
    try:return float(r[k])
    except (ValueError,KeyError,TypeError):return float('nan')
def valid(xs):return [x for x in xs if math.isfinite(x)]
def ci(xs):
    # Repeat-level, percentile bootstrap on the median. Not frame-level pseudo-replication.
    if len(xs)<3:return float('nan'),float('nan')
    rng=random.Random(9217);samples=sorted(st.median(rng.choices(xs,k=len(xs))) for _ in range(5000))
    return samples[124],samples[4874]
plan=read('plan.csv');tim=read('timing_summary.csv');quality=read('quality.csv');stages=read('pipeline_stages.csv');mem=read('memory.csv');temporal=read('temporal.csv')
planned={trial(r):int(r['samples']) for r in plan};done=Counter(trial(r) for r in tim);raw=Counter()
with (root/'timing_raw.csv').open(newline='') as f:
    for r in csv.DictReader(f):
        if math.isfinite(numeric(r,'gpu_ms')) and numeric(r,'gpu_ms')>0:raw[trial(r)]+=1
missing=set(planned)-set(done);extra=set(done)-set(planned);duplicates=[k for k,n in done.items() if n!=1];bad=[k for k,n in planned.items() if raw[k]!=n];invalid_times=[trial(r) for r in tim if not math.isfinite(numeric(r,'median_ms')) or numeric(r,'median_ms')<=0]
qkeys=Counter(key(r) for r in quality);missing_q={k[:4] for k in planned if k[4]==0 and not k[0].endswith(('-ao1','-ao2'))}-set(qkeys);duplicate_q=[k for k,n in qkeys.items() if n!=1]
invalid_ref=sum(r.get('reference_valid','1')!='1' for r in quality)
empty_roi=sum(numeric(r,'roi_fraction')==0 for r in quality)
report=f'Planned trials: {len(planned)}\nCompleted: {len(done)}\nMissing: {len(missing)}\nUnexpected: {len(extra)}\nDuplicate trials: {len(duplicates)}\nIncorrect raw counts: {len(bad)}\nInvalid timings: {len(invalid_times)}\nMissing quality cases: {len(missing_q)}\nDuplicate quality cases: {len(duplicate_q)}\nQuality rows with invalid reference (overflow or count mismatch): {invalid_ref}\nQuality rows with empty reference ROI: {empty_roi}\n'
(root/'validation.txt').write_text(report,encoding='utf-8');print(report,end='')
if (missing or extra or duplicates or bad or invalid_times or missing_q or duplicate_q) and not args.allow_partial:raise SystemExit('Incomplete/invalid run. Use --allow-partial for exploratory analysis only.')
# Exclude incomplete or duplicated trials even in exploratory mode.
tim=[r for r in tim if trial(r) in planned and done[trial(r)]==1 and raw[trial(r)]==planned[trial(r)] and trial(r) not in invalid_times]
by=defaultdict(list)
for r in tim:by[key(r)].append(r)
qmap={key(r):r for r in quality if qkeys[key(r)]==1 and r.get('reference_valid','1')=='1'};mmap={key(r):r for r in mem}
base={(r['pair_id'],int(r['repeat'])):numeric(r,'median_ms') for r in tim if r['method']=='wboit'}
anchor={(r['pair_id'],int(r['repeat'])):numeric(r,'median_ms') for r in tim if r['method']=='dawpdt' and r['kernel']=='3' and r.get('ablation','0')=='0'}
fields=['pair_id','method','kernel','ablation','experiment','width','height','geometry','layers','alpha_mode','alpha','lights','camera','sequence','sponza','n_repeats','median_ms','median_ci95_low','median_ci95_high','mean_ms','p95_frame_ms_median','wboit_speedup','wboit_ci95_low','wboit_ci95_high','anchored_over_method','rmse','roi_rmse','edge_rmse','psnr','local_ssim','roi_ssim','ms_ssim','alpha_rmse','alpha_mae','false_positive_fraction','false_negative_fraction','roi_fraction','reference_valid','logical_bpp','logical_bytes']
rows=[]
for k,rs in sorted(by.items()):
    t=[numeric(r,'median_ms') for r in rs];lo,hi=ci(t)
    ratio=[base[(r['pair_id'],int(r['repeat']))]/numeric(r,'median_ms') for r in rs if (r['pair_id'],int(r['repeat'])) in base];rl,rh=ci(ratio)
    ar=[anchor[(r['pair_id'],int(r['repeat']))]/numeric(r,'median_ms') for r in rs if (r['pair_id'],int(r['repeat'])) in anchor]
    row={f:rs[0].get(f,'') for f in fields[:15]};row.update(n_repeats=len(rs),median_ms=med(t),median_ci95_low=lo,median_ci95_high=hi,mean_ms=st.mean(numeric(r,'mean_ms') for r in rs),p95_frame_ms_median=med([numeric(r,'p95_ms') for r in rs]),wboit_speedup=med(ratio),wboit_ci95_low=rl,wboit_ci95_high=rh,anchored_over_method=med(ar))
    q=qmap.get(k,{});row.update({f:q.get(f,'') for f in ["rmse","roi_rmse","edge_rmse","psnr","local_ssim","roi_ssim","ms_ssim","alpha_rmse","alpha_mae","false_positive_fraction","false_negative_fraction","roi_fraction"]});row['reference_valid']='1' if q else '0';row.update({f:mmap.get(k,{}).get(f,'') for f in ['logical_bpp','logical_bytes']});rows.append(row)
write('publication_cases.csv',rows,fields)
# Per experiment summaries, no ratios between unpaired scenes; all quality scores from non-overflow references.
agg=defaultdict(list)
for r in rows:agg[(r['experiment']+('-ao1' if r['pair_id'].endswith('-ao1') else '-ao2' if r['pair_id'].endswith('-ao2') else '-ao0' if r['experiment']=='E14-ssao' else ''),r['method'],r['kernel'],r['ablation'])].append(r)
summary=[]
for k,rs in sorted(agg.items()):
    summary.append(dict(zip(['experiment','method','kernel','ablation'],k))|{'scene_count':len(rs),'paired_wboit_count':len(valid([numeric(r,'wboit_speedup') for r in rs])),'median_gpu_ms_across_scenes':med(valid([numeric(r,'median_ms') for r in rs])),'median_wboit_speedup':med(valid([numeric(r,'wboit_speedup') for r in rs])),'median_roi_rmse':med(valid([numeric(r,'roi_rmse') for r in rs])),'median_edge_rmse':med(valid([numeric(r,'edge_rmse') for r in rs])),'median_ms_ssim':med(valid([numeric(r,'ms_ssim') for r in rs]))})
write('experiment_summary.csv',summary,['experiment','method','kernel','ablation','scene_count','paired_wboit_count','median_gpu_ms_across_scenes','median_wboit_speedup','median_roi_rmse','median_edge_rmse','median_ms_ssim'])
sg=defaultdict(list)
for r in stages:sg[(*key(r),r['stage'])].append(numeric(r,'gpu_ms'))
write('stage_summary.csv',[dict(zip(['pair_id','method','kernel','ablation','stage'],k))|{'median_ms':med(valid(v)),'samples':len(v)} for k,v in sorted(sg.items())],['pair_id','method','kernel','ablation','stage','median_ms','samples'])
tg=defaultdict(list)
for r in temporal:
    if r['reference_overflow']=='0' and r.get('reference_valid','1')=='1':tg[(*key(r),r['sequence'])].append(r)
write('temporal_summary.csv',[dict(zip(['pair_id','method','kernel','ablation','sequence'],k))|{'valid_frames':len(v),'median_rmse':med(valid([numeric(r,'rmse') for r in v])),'median_temporal_residual_rmse':med(valid([numeric(r,'temporal_residual_rmse') for r in v])),'last_frame_rmse':numeric(max(v,key=lambda r:int(r['frame'])),'rmse')} for k,v in sorted(tg.items())],['pair_id','method','kernel','ablation','sequence','valid_frames','median_rmse','median_temporal_residual_rmse','last_frame_rmse'])
print('Wrote publication_cases.csv, experiment_summary.csv, stage_summary.csv, temporal_summary.csv. Speedup >1 means baseline slower than tested method. CI uses paired run medians, not individual frames.')
