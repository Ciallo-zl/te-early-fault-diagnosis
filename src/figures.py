from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import pandas as pd
F=Path('figures');F.mkdir(exist_ok=True)
navy='#183653';blue='#3469a5';teal='#00847b';red='#bf4c2c';gold='#e9a24f';gray='#718197'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.titleweight':'bold',
 'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a5b6c3',
 'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'text.color':navy,'axes.axisbelow':True,'pdf.fonttype':42})
def save(name):
    plt.savefig(F/(name+'.png'),dpi=320,bbox_inches='tight',pad_inches=.07)
    plt.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.07)
    plt.close()
def axis(ax,x=True):
    ax.grid(axis='y',color='#e0e6ec',lw=.8)
    if x:ax.set_xticks(range(5),[str(3*h) for h in H]);ax.set_xlabel('Observation time (min)')
    ax.tick_params(length=3)
def leg(a,**kw):a.legend(frameon=False,fontsize=9,**kw)
cm=LinearSegmentedColormap.from_list('ocean',['#f4f8f9','#98d6cd','#238987','#14395a'])
met=pd.read_csv(R/'metrics.csv')
means=met.groupby(['model','h']).mean(numeric_only=True)
eq=pd.read_csv(R/'equivalence.csv').query("split=='test' and h>=5")
abc=eq.acc_bound.values*100
acc=means.loc['AD'].accuracy.values*100
x=np.arange(5)
fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.5),layout='constrained')
axis(a);axis(b)
a.set_title('(a)  Accuracy and exact-input limit')
for v,l,c,m in [(abc,'Record limit',navy,'o'),(acc,'CNN + A + D',teal,'s'),(means.loc['opt'].accuracy*100,'Tuned LR',red,'^')]:
    a.plot(x,v,label=l,color=c,marker=m,lw=2,ms=5)
a.set_ylabel('Accuracy (%)');a.set_ylim(35,104);leg(a,loc='lower right')
b.set_title('(b)  Error share of all cases')
b.bar(x,100-abc,.6,color=navy,label='Forced by identical records')
b.bar(x,abc-acc,.6,bottom=100-abc,color='#74c4b6',label='Gap to record limit')
for j in x:b.text(j,101.3-acc[j],f'{100-acc[j]:.1f}',ha='center',fontsize=9)
b.set_ylim(0,61);b.set_ylabel('Error (%)');leg(b,loc='upper right')
save('01_error')
fig,axs=plt.subplots(2,4,figsize=(8.6,4.1),sharex=True,sharey=True,layout='constrained')
lc=pd.read_csv(R/'learning.csv')
for ax,k in zip(axs.flat,['DT','KNN','SVM','RF','ET','KM','LR','opt']):
    sub=lc[lc.model==k]
    axis(ax,False)
    ax.plot(sub.n_runs,sub.train_acc*100,'o-',ms=3,color=blue,label='Training')
    ax.plot(sub.n_runs,sub.val_acc*100,'s-',ms=3,color=red,label='Validation')
    ax.set_title({'opt':'Tuned LR','KM':'K-means'}.get(k,k))
    ax.set_xticks([40,200,400]);ax.set_ylim(25,105)
for a in axs[:,0]:a.set_ylabel('Accuracy (%)')
axs[0,0].legend(frameon=False,loc='lower left',fontsize=8)
fig.supxlabel('Training runs per class',fontsize=10)
save('02_learning')
fig,(a,b)=plt.subplots(1,2,figsize=(8.3,3.15),layout='constrained')
for ax,j,title in [(a,0,'(a)  Cross-entropy loss'),(b,1,'(b)  Accuracy (%)')]:
    axis(ax,False);ax.set_title(title)
    for k,col in [('base',blue),('AD',red)]:
        hist=np.stack([np.load(R/f'{k}_20_{s}.npz')['history'] for s in SEEDS])
        for stage,offset,style in [('train',0,'--'),('val',2,'-')]:
            z=hist[:,:,j+offset]*(100 if j else 1)
            m=z.mean(0);sd=z.std(0,ddof=1);xx=np.arange(1,25)
            ax.plot(xx,m,style,lw=1.8,color=col,label=('CNN' if k=='base' else 'CNN + A + D')+' / '+stage)
            ax.fill_between(xx,m-sd,m+sd,color=col,alpha=.1)
    ax.set_xlabel('Epoch');ax.set_xticks([1,6,12,18,24])
leg(a,loc='upper right')
save('03_training')
fig,(a,b)=plt.subplots(1,2,figsize=(8.3,3.3),layout='constrained')
axis(a);axis(b)
a.set_title('(a)  Macro F1 by observation time')
for k,l,col,marker in [('base','CNN',gray,'o'),('D','CNN + D',red,'^'),('AD','CNN + A + D',teal,'s')]:
    a.plot(x,means.loc[k].f1*100,label=l,color=col,marker=marker,ms=4,lw=1.6)
a.set_ylabel('Macro F1 (%)');leg(a,loc='lower right')
b.set_title('(b)  Added value of the reference')
v=pd.read_csv(R/'interaction.csv').query("reference=='D'")
m=v.AD_minus_ref.values*100
b.axhline(0,color=navy,lw=1)
b.errorbar(x,m,yerr=[m-v.lo.values*100,v.hi.values*100-m],color=teal,marker='o',capsize=4,lw=1.8)
b.set_ylabel('A + D minus D (pp)');b.set_xlim(-.35,4.35)
save('04_time')
conf=np.load(R/'confusions.npz')
for k,z in conf.items():
    fig,ax=plt.subplots(figsize=(6.25,5.2),layout='constrained')
    im=ax.imshow(z,cmap=cm,vmin=0,vmax=1)
    ax.set_xticks(range(C));ax.set_yticks(range(C));ax.set_xlabel('Predicted class');ax.set_ylabel('True class')
    ax.tick_params(labelsize=8,length=0,pad=5)
    for i,j in np.argwhere((z>=.05)|np.eye(C,dtype=bool)):
        ax.text(j,i,str(round(100*z[i,j])),color='white' if z[i,j]>.58 else navy,ha='center',va='center',fontsize=7.1)
    bar=fig.colorbar(im,ax=ax,shrink=.89,pad=.03,format=PercentFormatter(1))
    bar.set_label('Within-class share')
    save('CM_'+k)
fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.1),layout='constrained')
d=pd.read_csv(R/'delay.csv')
a.set_title('(a)  Paired test accuracy')
for j,row in d.iterrows():
    y=[row.random_acc,met.query("model=='AD' and h==20 and seed==@row.seed").accuracy.iloc[0],row.policy_acc]
    a.plot(range(3),np.array(y)*100,'o-',color=blue,alpha=.55,ms=4)
a.set_xticks([0,1,2],['Random','Fixed 60','Confidence']);a.set_ylabel('Accuracy (%)');axis(a,False);a.set_xlim(-.3,2.35)
b.set_title('(b)  Cases assigned to wait')
for j,row in d.iterrows():
    b.plot([30,120],[row.hard_before*100,row.hard_after*100],'o-',color=teal,alpha=.6,ms=4)
b.set_xlim(15,135);b.set_xticks([30,120],['30 min','120 min']);b.set_ylabel('Accuracy (%)');axis(b,False)
save('05_policy')
fig,axs=plt.subplots(1,2,figsize=(8.2,4.8),layout='constrained')
for ax,name,title in zip(axs,['normal_ties','recall'],['(a)  Identical to normal (%)','(b)  A + D recall (%)']):
    z=pd.read_csv(R/(name+'.csv'),index_col=0).values
    ax.imshow(z,cmap=cm,aspect='auto',vmin=0,vmax=1)
    ax.set_xticks(range(5),[str(h*3) for h in H]);ax.set_yticks(range(21));ax.tick_params(labelsize=8,length=0)
    ax.set_title(title);ax.set_xlabel('Observation time (min)');ax.set_ylabel('Class')
    for i,j in np.ndindex(z.shape):
        ax.text(j,i,str(round(100*z[i,j])),ha='center',va='center',color='white' if z[i,j]>.59 else navy,fontsize=8)
save('06_classes')
