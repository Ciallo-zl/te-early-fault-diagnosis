"""Select traditional classifiers exclusively by validation macro F1."""
from common import *
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
import time,csv
def model(kind,i=0,seed=11):
    if kind in ['RF','ET']:
        cls=RandomForestClassifier if kind=='RF' else ExtraTreesClassifier
        return cls(n_estimators=[160,320,320][i],max_features=['sqrt','sqrt',.2][i],random_state=seed,n_jobs=6)
    if kind=='DT':return DecisionTreeClassifier(min_samples_leaf=[1,4,12][i],random_state=seed)
    if kind=='KNN':return KNeighborsClassifier(n_neighbors=[5,11,21][i],weights='distance' if i else 'uniform')
    if kind=='LR':return LogisticRegression(C=[1,.1,10][i],max_iter=1500)
    if kind=='SVM':return SVC(C=[1,5,20][i],cache_size=600)
    if kind=='KM':return KMeans(n_clusters=C,n_init=15,random_state=seed)
    raise ValueError(kind)
def features(x,h):
    z=x[:,20:20+h]
    m=z.mean(1);s=z.std(1)
    rel=m-x[:,:20].mean(1)
    half=z[:,h//2:].mean(1)-z[:,:h//2].mean(1)
    diff=np.diff(z,axis=1)
    # Endpoint shift, innovation magnitude and exact hold fraction.
    dyn=[half,diff.std(1),np.abs(diff).max(1),(diff==0).mean(1)]
    def stack(blocks):return np.arcsinh(np.column_stack(blocks).astype('f4'))
    return {'MS':stack([m,s]),'ref':stack([m,s,rel]),'dyn':stack([m,s,*dyn]),'full':stack([m,s,rel,*dyn])}
def fit(kind,X,y,i=0,seed=11):
    sc=StandardScaler().fit(X)
    clf=model(kind,i,seed).fit(sc.transform(X),None if kind=='KM' else y)
    mapping=np.arange(C)
    if kind=='KM':
        counts=np.bincount(C*clf.labels_+y,minlength=C*C).reshape(C,C)
        rows,cols=linear_sum_assignment(-counts)
        mapping[rows]=cols
    return lambda x:mapping[clf.predict(sc.transform(x))],clf
def run():
    X,Y=load()
    y,v,t=Y
    def make(h):return [features(x,h) for x in X]
    a,b,c=make(20)
    kinds=['DT','KNN','LR','RF','ET','SVM','KM']
    summaries=[];curves=[];preds={};details={}
    def trial(kind,rep='MS',i=0,seed=11):
        start=time.perf_counter()
        pred,clf=fit(kind,a[rep],y,i,seed)
        f=score(v,pred(b[rep]))
        print(kind,rep,i,seed,round(f,5),flush=True)
        summaries.append([kind,rep,i,seed,f,time.perf_counter()-start])
        return pred,clf,f
    base={}
    for kind in kinds:
        pred,clf,base[kind]=trial(kind)
        preds[kind]=pred(c['MS'])
        if kind=='KM':
            details['ARI']=adjusted_rand_score(t,preds['KM'])
            details['NMI']=normalized_mutual_info_score(t,preds['KM'])
    winner=max(kinds[:-1],key=base.get)
    best=(base[winner],'MS',0)
    for rep in a:
        for i in range(3):
            if (rep,i)==('MS',0):continue
            pred,clf,f=trial(winner,rep,i)
            if f>best[0]:best=f,rep,i
    val,rep,i=best
    details.update({'base':base,'winner':winner,'feature':rep,'i':i,'val':val})
    save_json(R/'selection.json',details)
    for seed in SEEDS:
        pred,clf,f=trial(winner,rep,i,seed)
        preds['opt_20_'+str(seed)]=pred(c[rep])
        if seed==11 and hasattr(clf,'feature_importances_'):
            np.save(R/'importance.npy',clf.feature_importances_)
        if winner not in ['RF','DT','ET']:
            for j in SEEDS:preds['opt_20_'+str(j)]=preds['opt_20_11']
            break
    for h in H:
        if h==20:continue
        aa,bb,cc=make(h)
        pred,_=fit(winner,aa[rep],y,i)
        preds[f'opt_{h}_11']=pred(cc[rep])
        print('horizon',h,flush=True)
    np.savez_compressed(R/'classic.npz',**preds)
    with open(R/'search.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','features','config','seed','val_macro_f1','fit_val_s']);w.writerows(summaries)
    for kind in kinds+['opt']:
        alg,feat,idx=(winner,rep,i) if kind=='opt' else (kind,'MS',0)
        for n in [40,100,200,300,400]:
            mask=np.tile(np.arange(400)<n,C)
            pred,_=fit(alg,a[feat][mask],y[mask],idx)
            curves.append([kind,n,(pred(a[feat][mask])==y[mask]).mean(),(pred(b[feat])==v).mean()])
        print('curve',kind,flush=True)
    with open(R/'learning.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','n_runs','train_acc','val_acc']);w.writerows(curves)
if __name__=='__main__':run()
