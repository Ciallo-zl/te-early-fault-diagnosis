"""Reconstruct all scores from saved decisions. Indices always resample runs jointly."""
from common import *
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
P=R/'reports';P.mkdir(exist_ok=True)
y=np.load('data/test.npz')['y']; n=len(y)//C
W=np.random.default_rng(319).multinomial(n,[1/n]*n,size=2000).astype('f8')
def bootstrap(p):
    q=p.reshape(C,n)
    count=(q.T[:,:,None]==np.arange(C)).sum(1)
    hits=(q==np.arange(C)[:,None]).T
    tp=W@hits
    return np.stack([tp.sum(1)/(n*C),(2*tp/(n+W@count)).mean(1)],1)
summ=[];horiz=[];boots={};delays=[];matrices={}
def measure(key,ps,vals=None,h=20,ids=None):
    logs=[];cms=[];bs=[]
    for j,p in enumerate(ps):
        report=classification_report(y,p,zero_division=0,output_dict=True)
        label=key+'_'+('adaptive' if key=='policy' else str(h))+'_'+str(ids[j] if ids else 11)
        table=pd.DataFrame(report).T
        table.loc['accuracy']=[np.nan,np.nan,report['accuracy'],len(y)]
        table.to_csv(P/(label+'.csv'),index_label='class')
        cm=confusion_matrix(y,p,labels=np.arange(C))
        a=report['macro avg']
        row=[report['accuracy'],a['f1-score'],a['precision'],a['recall'],cm[0,0]/n]
        logs.append(row)
        horiz.append([key,np.nan if key=='policy' else h,ids[j] if ids else 11,*row,vals[j] if vals else np.nan])
        cms.append(cm)
        if h==20: bs.append(bootstrap(p))
    if h==20:
        boots[key]=np.mean(bs,axis=0)
        matrices[key]=np.mean(cms,axis=0)/n
        lo,hi=np.quantile(boots[key][:,1],[.025,.975])
        summ.append([key,*np.mean(logs,axis=0),np.std(logs,axis=0,ddof=1)[1] if len(logs)>1 else np.nan,lo,hi,np.mean(vals) if vals else np.nan])
    return np.mean(cms,axis=0)/n
sel=json.loads((R/'selection.json').read_text())
classic=np.load(R/'classic.npz')
for k,v in sel['base'].items():measure(k,[classic[k]],[v])
for h in H:
    measure('opt',[classic[f'opt_{h}_11']],[sel['val']] if h==20 else None,h)
su=np.load(R/'supplement.npz')
measure('supp',[su['pred']],[float(su['val'])])
def result(mode,h,seed):return np.load(R/f'{mode}_{h}_{seed}.npz')
recalls={}
for h in H:
    for mode in (['base','A','D','AD','swap'] if h==20 else ['base','D','AD']):
        data=[result(mode,h,seed) for seed in SEEDS]
        cm=measure(mode,[a['pred'] for a in data],[float(a['best']) for a in data],h,SEEDS)
        if mode=='AD':recalls[str(h)]=cm.diagonal()
policy=[];gap=[]
for seed in SEEDS:
    thr=np.quantile(np.load(R/f'val_conf_{seed}.npy'),1/3)
    a,b=[result('AD',h,seed) for h in [10,40]]
    defer=a['prob'].max(1)<thr
    p=np.where(defer,b['pred'],a['pred'])
    policy.append(p)
    u=defer.mean()
    expected=(1-u)*(a['pred']==y).mean()+u*(b['pred']==y).mean()
    gap.append(W@((p==y).astype(float)-(1-u)*(a['pred']==y)-u*(b['pred']==y)).reshape(C,n).mean(0)/n)
    delays.append([seed,thr,u,30+90*u,expected,(p==y).mean(),score(y,p),(a['pred'][~defer]==y[~defer]).mean(),(a['pred'][defer]==y[defer]).mean(),(b['pred'][defer]==y[defer]).mean()])
np.savez_compressed(R/'policy.npz',pred=policy)
measure('policy',policy,ids=SEEDS)
pd.DataFrame(delays,columns='seed threshold defer mean_minutes random_acc policy_acc policy_f1 early_acc hard_before hard_after'.split()).to_csv(R/'delay.csv',index=False)
pd.DataFrame(recalls).to_csv(R/'recall.csv',index_label='class')
np.savez(R/'confusions.npz',**matrices)
cols='accuracy f1 precision recall normal'.split()
df=pd.DataFrame(summ,columns=['model',*cols,'f1_sd','lo','hi','val'])
df.to_csv(R/'summary.csv',index=False)
pd.DataFrame(horiz,columns=['model','h','seed',*cols,'val']).to_csv(R/'metrics.csv',index=False)
pairs=[]
for a,b in [('AD','base'),('AD','D'),('AD','A'),('AD','swap'),('D','base'),('opt','LR'),('supp','LR'),('AD','opt'),('policy','AD')]:
    diff=boots[a]-boots[b]
    for j,col in enumerate(['accuracy','f1']):
        avg=df.set_index('model')[col]
        pairs.append([a,b,col,avg[a]-avg[b],*np.quantile(diff[:,j],[.025,.975])])
pairs.append(['policy','matched_random','accuracy',np.mean([d[5]-d[4] for d in delays]),*np.quantile(np.mean(gap,0),[.025,.975])])
pd.DataFrame(pairs,columns=['a','b','metric','delta','lo','hi']).to_csv(R/'paired.csv',index=False)
print(df.round(4).to_string(index=False))
