"""Convert the four original TE tables to compact, chronological model inputs.
Run from the project directory. Requires pyarrow only at this stage.
"""
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
import hashlib, json, zipfile, tempfile, sys
url='https://www.kaggle.com/api/v1/datasets/download/edmos07/tennesseeeastmanprocessrieth-et-al-2017-parquet'
src=Path(sys.argv[1] if len(sys.argv)>1 else 'work/source.zip')
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
out=Path('data')
out.mkdir(exist_ok=True)
meta={'url':url,'doi':'10.7910/DVN/6C3JR1','sha256':digest(src),'tables':{}}
names=[f'xmeas_{i}' for i in range(1,42)]+[f'xmv_{i}' for i in range(1,12)]
meta['channels']=names
with zipfile.ZipFile(src) as archive:
    for phase,onset,length in [('Training',20,500),('Testing',160,960)]:
        X=np.full((21,500,100,52),np.nan,dtype='f4')
        seen=np.zeros((21,500,length),dtype='uint8')
        for kind in ['FaultFree','Faulty']:
            key=f'TEP_{kind}_{phase}.parquet'
            with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
                path=archive.extract(key,tmp)
                pf=pq.ParquetFile(path)
                assert pf.schema.names==['faultNumber','simulationRun','sample']+names
                meta['tables'][key]=[pf.metadata.num_rows,digest(path)]
                print(key,pf.metadata.num_rows,flush=True)
                for batch in pf.iter_batches(50000):
                    idx=np.stack([col.to_numpy() for col in batch.columns[:3]])
                    assert np.all(idx==idx.astype(int))
                    y,r,t=idx.astype(int)
                    r-=1;t-=1
                    assert (y==0).all() if kind=='FaultFree' else (y.min()>=1 and y.max()<=20)
                    assert r.min()>=0 and r.max()<500 and t.min()>=0 and t.max()<length
                    np.add.at(seen,(y,r,t),1)
                    keep=(t>=onset-20)&(t<onset+80)
                    X[y[keep],r[keep],t[keep]-onset+20]=np.column_stack([c.to_numpy()[keep] for c in batch.columns[3:]])
                del pf,batch
        assert np.all(seen==1) and np.isfinite(X).all()
        if phase=='Training':
            perm=np.random.default_rng(2026).permutation(500)
            subsets=[('train',np.sort(perm[:400])),('val',np.sort(perm[400:]))]
        else:subsets=[('test',np.arange(500))]
        for name,runs in subsets:
            data=X[:,runs].reshape(-1,100,52)
            Y=np.repeat(np.arange(21),len(runs))
            R=np.tile(runs+1,21)
            np.savez_compressed(out/(name+'.npz'),x=data,y=Y,run=R,sample=np.arange(onset-19,onset+81),channels=names)
            meta[name]={'shape':data.shape,'samples':[onset-19,onset+80],'x_hash':hashlib.sha256(data.tobytes()).hexdigest()}
            print(name,meta[name],flush=True)
        del X,data
(out/'source.json').write_text(json.dumps(meta,indent=2))
