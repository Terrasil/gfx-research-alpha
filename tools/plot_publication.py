#!/usr/bin/env python3
"""Optional publication plots. pip install matplotlib; run analyzer first."""
import csv,math,sys
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
root=Path(sys.argv[1]);out=root/'plots';out.mkdir(exist_ok=True)
with (root/'publication_cases.csv').open() as f:rows=list(csv.DictReader(f))
for exp,x in [('E1-depth','layers'),('E2-light','lights'),('E3-resolution','height'),('E4-opacity','alpha')]:
    for y in ['median_ms','roi_rmse','edge_rmse','wboit_speedup']:
        groups=defaultdict(list)
        for r in rows:
            if r['experiment']!=exp or r['ablation']!='0':continue
            try:a,b=float(r[x]),float(r[y])
            except ValueError:continue
            if math.isfinite(b):groups[r['method']].append((a,b))
        if not groups:continue
        fig,ax=plt.subplots(figsize=(9,5))
        for method,data in sorted(groups.items()):
            data.sort();ax.plot([a for a,b in data],[b for a,b in data],marker='o',label=method)
        ax.set(xlabel=x,ylabel=y,title=exp);ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/f'{exp}-{y}.png',dpi=180);fig.savefig(out/f'{exp}-{y}.svg');plt.close(fig)
print('Plots:',out)
