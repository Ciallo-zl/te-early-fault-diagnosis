"""Exact-input equivalence diagnostics for the released float32 arrays."""
from common import *
import hashlib,csv
def check():
    pre_seen=set();rows=[];report={}
    for s in SPLIT:
        a=np.load(f'data/{s}.npz')
        x=a['x'];run=a['run'];y=a['y'];n=len(y)//C
        assert hashlib.sha256(x.tobytes()).hexdigest()==json.loads(Path('data/source.json').read_text())[s]['x_hash']
        z=x.reshape(C,n,100,52)
        assert np.all(z[:,:,:20]==z[:1,:,:20])
        pre=set(map(bytes,z[0,:,:20]))
        assert len(pre)==n and not pre.intersection(pre_seen)
        pre_seen.update(pre)
        report[s]={'groups':n,'unique_pre':len(pre),'n':len(y)}
        if s=='train':train_runs=set(run)
        if s=='val':assert not train_runs.intersection(run)
        for h in [0,1,2,3,4,5,10,20,40,80]:
            # Exact byte strings as keys, never just a hash. Compute tie groups and best count.
            from collections import Counter,defaultdict
            cnt=defaultdict(Counter)
            for label,rec in zip(y,x[:,:20+h]):
                cnt[rec.tobytes()][int(label)]+=1
            ceiling=sum(max(c.values()) for c in cnt.values())
            ties=Counter(tuple(sorted(c)) for c in cnt.values() if len(c)>1)
            rows.append([s,h,len(y),len(cnt),ceiling,ceiling/len(y),str(ties.most_common(5))])
            del cnt
        print(s,report[s],flush=True)
    with open(R/'equivalence.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['split','h','n','unique','correct_bound','acc_bound','frequent_label_ties']);w.writerows(rows)
    save_json(R/'audit.json',report)
if __name__=='__main__':check()
