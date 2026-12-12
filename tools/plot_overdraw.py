#!/usr/bin/env python3
"""Generate comparable overdraw heatmaps from exact single-channel PFM counts.
Usage: python tools/plot_overdraw.py results/my-run
Requires numpy and matplotlib. All plots share one integer colour scale.
"""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]);out=root/'overdraw_figures';out.mkdir(exist_ok=True)
def pfm(path):
    with path.open('rb') as f:
        assert f.readline().strip()==b'Pf',path
        w,h=map(int,f.readline().split());scale=float(f.readline())
        data=np.fromfile(f,dtype='<f4' if scale<0 else '>f4')
    if data.size!=w*h:raise ValueError(f'Bad size: {path}')
    return np.flipud(data.reshape(h,w))*abs(scale)
paths=sorted((root/'captures').glob('*-overdraw.pfm'))
if not paths:raise SystemExit('No overdraw captures found')
maximum=max(1,max(float(pfm(p).max()) for p in paths))
for p in paths:
    im=pfm(p);fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
    view=ax.imshow(im,cmap='magma',vmin=0,vmax=maximum,interpolation='nearest');ax.axis('off')
    fig.colorbar(view,ax=ax,label='Visible transparent fragments per pixel',shrink=.8)
    fig.savefig(out/(p.stem+'.png'),dpi=160);plt.close(fig)
print(f'Generated {len(paths)} maps, common scale 0–{maximum:g}')
