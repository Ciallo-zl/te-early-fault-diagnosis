"""Shared data and metric definitions. Run all scripts from the project root."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='3'
from pathlib import Path
import json, numpy as np
R=Path('results');R.mkdir(exist_ok=True)
M=Path('models');M.mkdir(exist_ok=True)
SPLIT=['train','val','test']
H=[5,10,20,40,80]
SEEDS=[11,29,47,71,97]
C=21
def load():
    xs=[];ys=[]
    for s in SPLIT:
        with np.load(f'data/{s}.npz') as d:
            x,y,r=d['x'],d['y'],d['run']
            assert np.array_equal(y,np.repeat(np.arange(C),len(y)//C))
            assert np.all(r.reshape(C,-1)==r[:len(y)//C]) and np.isfinite(x).all()
            xs.append(x);ys.append(y)
    # Fit scaling on the 400 normal training trajectories only.
    normal=xs[0][ys[0]==0].astype('float64')
    mu=normal.mean((0,1));sd=normal.std((0,1))
    assert sd.min()>0
    for x in xs:
        x-=mu;x/=sd
    return xs,ys
def score(y,p):
    cm=np.bincount(y*C+p,minlength=C*C).reshape(C,C)
    return float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)))
def save_json(file,obj):
    Path(file).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
