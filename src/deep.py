"""Factorial input ablation with constant network size and budget."""
from common import *
import torch,copy,time,sys
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(3)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
device='cuda' if torch.cuda.is_available() else 'cpu'
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for c,d,k in [(156,96,5),(96,96,3),(96,96,3)]:
            layers.extend([nn.Conv1d(c,d,k,padding=k//2,bias=False),nn.BatchNorm1d(d),nn.GELU()])
        self.conv=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(288,C))
    def forward(self,x):
        z=self.conv(x)
        return self.head(torch.cat([z.mean(-1),z.amax(-1),z.std(-1,unbiased=False)],1))
def encode(x,h,mode):
    z=x[:,20:20+h]
    a=x[:,:20].mean(1,keepdim=True)
    if mode=='swap':
        # Same label-independent permutation for all 21 cases. Shared prehistories verified in audit.
        a=a.reshape(C,-1,1,52).roll(1,1).flatten(0,1)
    delta=z-a if mode in ['A','AD','swap'] else torch.zeros_like(z)
    diff=z.diff(dim=1,prepend=z[:,:1]) if mode in ['D','AD','swap'] else torch.zeros_like(z)
    return torch.asinh(torch.cat([z,delta,diff],2)).transpose(1,2).contiguous()
@torch.no_grad()
def infer(net,x):
    net.eval()
    return torch.cat([net(b) for b in x.split(512)])
def run(h,mode,seed,X,Y):
    name=f'{mode}_{h}_{seed}'
    fn=R/(name+'.npz')
    if fn.exists():return
    t=time.perf_counter()
    torch.manual_seed(seed)
    net=Net().to(device)
    count=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.0001)
    train,val=[encode(x,h,mode) for x in X[:2]]
    logs=[];best=-1
    for ep in range(24):
        net.train()
        totals=torch.zeros(2,device=device)
        for ids in torch.randperm(len(train),device=device).split(256):
            opt.zero_grad(set_to_none=True)
            out=net(train[ids])
            loss=F.cross_entropy(out,Y[0][ids])
            loss.backward()
            opt.step()
            totals+=torch.stack([loss.detach()*len(ids),(out.detach().argmax(1)==Y[0][ids]).sum()])
        sched.step()
        v=infer(net,val)
        p=v.argmax(1)
        f1=score(Y[1].cpu().numpy(),p.cpu().numpy())
        logs.append([*(totals/len(train)).tolist(),F.cross_entropy(v,Y[1]).item(),(p==Y[1]).float().mean().item(),f1])
        if f1>best:
            best=f1;state=copy.deepcopy(net.state_dict());epoch=ep+1
    net.load_state_dict(state)
    torch.save({k:v.cpu() for k,v in state.items()},M/(name+'.pt'))
    logits=infer(net,encode(X[2],h,mode))
    elapsed=time.perf_counter()-t
    np.savez_compressed(fn,pred=logits.argmax(1).cpu().numpy(),prob=logits.softmax(1).cpu().numpy(),
                        history=logs,best=best,epoch=epoch,seconds=elapsed,nparams=count)
    print(name,round(best,4),epoch,round(elapsed,2),flush=True)
if __name__=='__main__':
    print(device,torch.__version__,torch.cuda.get_device_name() if device=='cuda' else '',flush=True)
    xs,ys=load()
    X=[torch.from_numpy(x).to(device) for x in xs]
    Y=[torch.from_numpy(y).long().to(device) for y in ys]
    for seed in SEEDS:
        for mode in ('base','AD','A','D','swap'):
            run(20,mode,seed,X,Y)
    for h in H:
        for mode in ('base','AD'):
            run(h,mode,11,X,Y)
