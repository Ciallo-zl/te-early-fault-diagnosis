"""Alternative deferral scores using the same trained AD checkpoints and validation budget."""
from deep import *
import pandas as pd
def scores(p):
    top2=np.sort(p,axis=1)[:,-2:]
    return {'max':p.max(1),'gap':top2[:,1]-top2[:,0],'negentropy':(p*np.log(np.maximum(p,1e-30))).sum(1)}
if __name__=='__main__':
    xs,ys=load();y=ys[2]
    rows=[]
    for i,seed in enumerate(SEEDS):
        net=Net().to(device)
        net.load_state_dict(torch.load(M/f'AD_10_{seed}.pt',map_location=device,weights_only=True))
        v=scores(infer(net,encode(torch.from_numpy(xs[1]).to(device),10,'AD')).softmax(1).cpu().numpy())
        a,b=[np.load(R/f'AD_{h}_{seed}.npz') for h in (10,40)]
        for key,conf in scores(a['prob']).items():
            threshold=np.quantile(v[key],1/3)
            wait=conf<threshold
            p=np.where(wait,b['pred'],a['pred'])
            if key=='max':assert np.array_equal(p,np.load(R/'policy.npz')['pred'][i])
            random=(1-wait.mean())*(a['pred']==y).mean()+wait.mean()*(b['pred']==y).mean()
            rows.append([seed,key,threshold,wait.mean(),30+90*wait.mean(),(p==y).mean(),score(y,p),random,(p[y==0]==0).mean()])
    df=pd.DataFrame(rows,columns='seed rule threshold chance minutes acc f1 random_acc normal'.split())
    df.to_csv(R/'rules.csv',index=False)
    print(df.groupby('rule').mean().to_string())
