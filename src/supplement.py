"""Exploratory LR optimization after observing validation-test discrepancy. No test labels for selection."""
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import csv
def describe(x):
    z=x[:,20:40];m=z.mean(1);s=z.std(1)
    ref=m-x[:,:20].mean(1)
    d=np.diff(z,axis=1).std(1)
    def cat(*parts):return np.arcsinh(np.column_stack(parts))
    return {'magnitude':cat(m,s,abs(m),abs(ref)),
            'variability':cat(s,d,abs(m),abs(ref)),
            'multiscale':cat(s,d,abs(m),abs(ref),abs(z[:,:10].mean(1)-z[:,10:].mean(1)),z.max(1)-z.min(1))}
if __name__=='__main__':
    xs,ys=load()
    a,b=map(describe,xs[:2])
    records=[];best=-1
    for kind in a:
        sc=StandardScaler().fit(a[kind])
        for c in [.003,.01,.03,.1,1.]:
            model=LogisticRegression(C=c,max_iter=1000).fit(sc.transform(a[kind]),ys[0])
            f=score(ys[1],model.predict(sc.transform(b[kind])))
            records.append([kind,c,f])
            if f>best:best=f;pick=(kind,c,sc,model)
    kind,c,sc,model=pick
    print(kind,c,best,flush=True)
    np.savez(R/'supplement.npz',val=best,kind=kind,c=c,pred=model.predict(sc.transform(describe(xs[2])[kind])))
    with open(R/'supplement.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['features','C','validation_F1']);w.writerows(records)
