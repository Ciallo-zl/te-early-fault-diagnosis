"""Exploratory paired comparisons and transfer of delayed decisions to LR."""
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pandas as pd
from classic import features
X,Y=load()
y=Y[2]
n=500
W=np.random.default_rng(319).multinomial(n,[1/n]*n,size=2000).astype('f8')
def resample(p):
    q=p.reshape(C,n)
    counts=(q.T[:,:,None]==np.arange(C)).sum(1)
    hits=(q==np.arange(C)[:,None]).T
    return (2*(W@hits)/(n+W@counts)).mean(1)
def compare(a,b):
    est=np.mean([score(y,u)-score(y,v) for u,v in zip(a,b)])
    dif=np.mean([resample(u)-resample(v) for u,v in zip(a,b)],0)
    return [est,*np.quantile(dif,[.025,.975])]
rows=[]
for h in H:
    preds={k:[np.load(R/f'{k}_{h}_{s}.npz')['pred'] for s in SEEDS] for k in ['AD','base','D']}
    for k in ['base','D']:rows.append([h,k,*compare(preds['AD'],preds[k])])
pd.DataFrame(rows,columns=['h','reference','AD_minus_ref','lo','hi']).to_csv(R/'interaction.csv',index=False)
print(rows)
# Apply the same budget and threshold rule to the validation-selected logistic model.
def logistic(h):
    a,b,c=[features(x,h)['MS'] for x in X]
    sc=StandardScaler().fit(a)
    clf=LogisticRegression(C=.1,max_iter=1500).fit(sc.transform(a),Y[0])
    pred=clf.predict(sc.transform(c))
    assert np.array_equal(pred,np.load(R/'classic.npz')[f'opt_{h}_11'])
    return clf.predict_proba(sc.transform(b)).max(1),clf.predict_proba(sc.transform(c)).max(1),pred
v,conf,a=logistic(10)
b=logistic(40)[2]
defer=conf<np.quantile(v,1/3)
p=np.where(defer,b,a)
np.savez_compressed(R/'lr_policy.npz',pred=p,defer=defer)
d={'threshold':float(np.quantile(v,1/3)),'defer':float(defer.mean()),'minutes':float(30+90*defer.mean()),
   'precision':float(np.mean([np.sum((p==i)&(y==i))/max((p==i).sum(),1) for i in range(C)])),
   'acc':float((p==y).mean()),'f1':score(y,p),'normal':float((p[y==0]==0).mean()),
   'paired_F1_vs_opt':compare([p],[np.load(R/'classic.npz')['opt_20_11']]),
   'random_acc':float((1-defer.mean())*(a==y).mean()+defer.mean()*(b==y).mean())}
print(d);save_json(R/'lr_policy.json',d)
# Per-run exact equality with the normal case, not used in any classifier.
raw=np.load('data/test.npz')['x'].reshape(C,500,100,52)
pd.DataFrame({str(h):(raw[:,:,:20+h]==raw[0,:,:20+h]).all((2,3)).mean(1) for h in H}).to_csv(R/'normal_ties.csv',index_label='class')
