"""Offline check. By default use saved decisions. --weights also runs every CNN."""
from common import *
import sys,hashlib, csv
meta=json.loads(Path('data/source.json').read_text())
for part in SPLIT:
    d=np.load(f'data/{part}.npz')
    assert hashlib.sha256(d['x'].tobytes()).hexdigest()==meta[part]['x_hash']
    assert np.array_equal(d['y'],np.repeat(np.arange(C),len(d['y'])//C))
y=d['y']
models=list(M.glob('*.pt'))
assert len(models)==85
classic=np.load(R/'classic.npz')
records={}
for row in csv.DictReader(open(R/'metrics.csv')):
    key=row['model'];seed=int(row['seed'])
    h=int(float(row['h'])) if row['h'] else 0
    if key=='policy':
        a,b=[np.load(R/f'AD_{k}_{seed}.npz') for k in [10,40]]
        thr=np.quantile(np.load(R/f'val_conf_{seed}.npy'),1/3)
        p=np.where(a['prob'].max(1)<thr,b['pred'],a['pred'])
        assert np.array_equal(p,np.load(R/'policy.npz')['pred'][SEEDS.index(seed)])
    elif key=='supp':p=np.load(R/'supplement.npz')['pred']
    elif key=='opt':p=classic[f'opt_{h}_{seed}']
    elif key in classic:p=classic[key]
    else:
        a=np.load(R/f'{key}_{h}_{seed}.npz')
        p=a['pred']
        assert np.all(p==a['prob'].argmax(1)) and a['history'].shape==(24,5)
        assert a['epoch']==a['history'][:,4].argmax()+1
    assert len(p)==10500 and abs(score(y,p)-float(row['f1']))<1e-9
    assert abs(np.mean(p==y)-float(row['accuracy']))<1e-9
    records[key,h,seed]=score(y,p)
assert len(records)==103
for row in csv.DictReader(open(R/'summary.csv')):
    f=np.mean([v for (k,h,s),v in records.items() if row['model']==k and h in (0,20)])
    assert abs(f-float(row['f1']))<1e-9
print('PASS: 3 data arrays, 103 sets of predictions, accuracy, macro F1, validation epochs and decision rule.')
if '--weights' in sys.argv:
    from deep import torch,Net,encode,device,infer
    xs,ys=load()
    x=torch.from_numpy(xs[2]).to(device)
    net=Net().to(device)
    mismatches=0
    for m in models:
        k,h,seed=m.stem.split('_')
        net.load_state_dict(torch.load(m,map_location=device,weights_only=True))
        p=infer(net,encode(x,int(h),k)).argmax(1).cpu().numpy()
        mismatches+=int(np.count_nonzero(p!=np.load(R/(m.stem+'.npz'))['pred']))
    print(f'{len(models)} checkpoints, {len(models)*len(y)} predictions, {mismatches} mismatches on {device}')
    if mismatches:raise SystemExit('Check precision and software versions.')
