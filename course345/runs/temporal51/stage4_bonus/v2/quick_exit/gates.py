"""Frozen LSTM, Task 4, local prefix diagnostics. Run in course345 with python -B."""
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
from pathlib import Path
import numpy as np, csv, hashlib, json, time
import torch
from torch import nn
torch.set_num_threads(2)
sys.path.insert(0,str(Path.cwd()))
from study import temporal51_bonus4 as tr, temporal51_bonus4_spn as sp
D=Path(__file__).resolve().parent.parent
O=D/'quick_exit'
BUDGETS=('2','3','5','tau80')
SEEDS=(5511,5512,5513)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with np.load(p) as a:return [a[k] for k in a.files]
def dump(name,data):
    (O/name).write_text(json.dumps(data,indent=2,allow_nan=False))
def save(name,rows):
    with (O/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def replay(d,rows,clf):
    return sp.replay(d,rows,clf,256)
def inputs(x,pred,step):
    # step is the 1-based count observed so far. No EOF, total, labels or ids.
    prev=np.maximum(np.arange(len(x))-1,0)
    first=step==1
    p=x[:,-2];m=x[:,-1]
    u=np.where(first,0,p[prev]);v=np.where(first,0,m[prev])
    same=(pred==pred[prev])&~first
    h=x[:,:-2]
    H=np.where(first[:,None],0,h[prev])
    scalar=np.column_stack([p,m,np.log(np.maximum(p,1e-7)),np.log(np.maximum(1-p,1e-7)),
        u,v,p-u,m-v,same,first,step==2,step==3,np.log(step),np.minimum(step-1,10)/10,
        np.where(first,0,np.linalg.norm(h-H,axis=1)),np.linalg.norm(h,axis=1)]).astype('f')
    return np.column_stack([scalar,h,H])
def attach(r):
    r['t']=np.arange(len(r['pred']))-np.repeat(r['start'],r['n'])+1
    r['features']=inputs(r['x'],r['pred'],r['t'])
    r['confidence']=r['x'][:,-2]
    r['mori']=r['x'][:,-1]+.25*(r['t']-1)
def first(r,s,q):return sp.first(s,q,r['start'],r['end'])
def fixed(r,k):
    return first(r,r['confidence'],.8) if k=='tau80' else np.minimum(r['start']+int(k)-1,r['end'])
def mean(r,at):return float(np.mean(at-r['start']+1))
def calibrate(r,s,k):
    target=mean(r,fixed(r,k));lo=float(s.min())-1.;hi=float(s.max())+1.
    for _ in range(42):
        mid=(lo+hi)/2
        if mean(r,first(r,s,mid))<target:lo=mid
        else:hi=mid
    return min([lo,hi],key=lambda q:abs(mean(r,first(r,s,q))-target))
def targets(r):
    # Labels, terminal events and future trajectory outcomes only for offline supervision on fit.
    hit=(r['pred']==np.repeat(r['y'],r['n'])).astype('f')
    p=r['confidence']
    low_loss=hit*(p>=np.exp(-(.3+.26*np.minimum(r['t']-1,8))))
    at=np.arange(len(p));live=np.ones(len(p),bool);live[r['end']]=False
    y=[low_loss,hit]
    # Force one more observation, then follow a fixed Mori policy calibrated on fit.
    # Four horizons share a single multivariate regressor. No per-trajectory oracle.
    for k in BUDGETS:
        q=calibrate(r,r['mori'],k)
        take=(r['mori']>=q)|~live
        nxt=np.minimum.accumulate(np.where(take,at,len(p))[::-1])[::-1]
        dest=nxt[at[live]+1]
        assert np.all(dest<=np.repeat(r['end'],r['n'])[live])
        gain=np.zeros(len(p),'f');cost=gain.copy()
        gain[live]=hit[dest]-hit[live]
        cost[live]=dest-at[live]
        y.extend([gain,cost])
    return np.column_stack(y).astype('f'),live
def model(width,n):
    return nn.Sequential(nn.Linear(width,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,n))
def train(seed,r):
    y,live=targets(r)
    torch.manual_seed(seed)
    features=r['features']
    mu=features.mean(0,dtype='d').astype('f'); sd=features.std(0,dtype='d').astype('f').clip(.0001)
    data=torch.from_numpy(np.clip((features-mu)/sd,-6,6))
    weights=[]
    for i,(name,cols) in enumerate([('FrameExit',2),('Correct',2),('WaitReturn',8)]):
        mask=np.flatnonzero(live) if i==2 else np.arange(len(y))
        x=data[mask];t=torch.from_numpy(y[mask])
        net=model(x.shape[1],cols if i==2 else 1)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        for ep in range(6):
            net.train()
            for ix in torch.randperm(len(mask)).split(1024):
                z=net(x[ix]);b=t[ix]
                if i==2:
                    loss=(z[:,::2]-b[:,2::2]).square().mean()+.05*(1+torch.nn.functional.softplus(z[:,1::2])-b[:,3::2]).square().mean()
                else:loss=nn.functional.binary_cross_entropy_with_logits(z[:,0],b[:,i])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        weights.append(net.eval().state_dict())
        print(seed,name,'fit OK',flush=True)
    path=O/f'gates{seed}.pt'
    torch.save((torch.from_numpy(mu),torch.from_numpy(sd),weights),path)
    return reload(path)
def reload(path):
    mu,sd,states=torch.load(path,map_location='cpu',weights_only=True)
    nets=[]
    for a in states:
        net=model(len(mu),len(a['4.bias']))
        net.load_state_dict(a);nets.append(net.eval())
    return mu,sd,nets
@torch.no_grad()
def gate_scores(bundle,a):
    mu,sd,nets=bundle
    x=((torch.from_numpy(a)-mu)/sd).clamp(-6,6)
    f,c,w=[net(x) for net in nets]
    rate=-w[:,::2]/(1+nn.functional.softplus(w[:,1::2]))
    return torch.cat([f,c,rate],dim=1).double().numpy()
def score(r,bundle,actor):
    out=gate_scores(bundle,r['features'])
    return {'Confidence':r['confidence'],'Mori':r['mori'],'SPN':sp.actor(actor,r['x'])[0],
            'FrameExit':out[:,0],'Correct':out[:,1],'WaitReturn':out[:,2:]}
def select(s,k):return s[:,BUDGETS.index(k)] if s.ndim==2 else s
def thresholds(cal,scores,prior):
    rows={}
    for k in BUDGETS:
        rows[k]={}
        for name,x in scores.items():
            s=select(x,k)
            if name in ['Confidence','SPN']:
                q=prior['budget'][k]['conf' if name=='Confidence' else 'spn']['threshold']
            else:q=calibrate(cal,s,k)
            rows[k][name]=dict(threshold=float(q),cal_mean=mean(cal,first(cal,s,q)),target=mean(cal,fixed(cal,k)))
    return rows
def causal(d,gs,clf,bundle,actor):
    rr=gs['fit'];j=rr[d['n'][rr]>=8][:128]; assert len(j)==128
    sub=(d['n'].cumsum()-d['n'])[j,None]+np.arange(8)
    z,v=[d[k][sub].astype('f') for k in ('z','v')]
    def run(a,b):
        x,y=sp.observe(clf,a,b)
        step=np.tile(np.arange(1,9),len(j))
        flat=x.reshape(-1,x.shape[-1])
        g=gate_scores(bundle,inputs(flat,y.ravel(),step))
        return np.column_stack([g,sp.actor(actor,flat)[0],flat,y.ravel()]).reshape(len(j),8,-1)
    base=run(z,v)
    for cut in [1,2,3,5,7]:
        a=z.copy();b=v.copy();a[:,cut:]=99;b[:,cut:]=99
        np.testing.assert_array_equal(base[:,:cut],run(a,b)[:,:cut])
    a=z.copy();b=v.copy();a[:-1]=99;b[:-1]=99
    np.testing.assert_array_equal(base[-1],run(a,b)[-1])
    return dict(N=len(j),suffix99_max_diff=0.,state_reset=True,cuts=[1,2,3,5,7])
def data():
    assert sha(D/'roles.csv')==read(D/'roles_audit.json')['roles_sha256']
    d,m=tr.load_data(D/'val','val','all')
    assert m['recipe']=='long50_gray128_G_only_seed42_epoch50'
    gs=tr.roles(d,D/'roles.csv','both')
    assert {k:len(v) for k,v in gs.items()}==dict(fit=34500,cal=13800,eval=12075)
    return d,gs
def fit():
    tic=time.perf_counter()
    d,gs=data()
    for seed in SEEDS:
        q=D/f'run{seed}'/'spn';clf=load(q/'classifier.npz');actor=load(q/'actor.npz')
        assert read(q/'results.json')['cache']['val']==read(D/'val/manifest.json')
        start=time.perf_counter()
        r=replay(d,gs['fit'],clf);attach(r)
        print(seed,'replay',round(time.perf_counter()-start,2),flush=True)
        bundle=train(seed,r);del r
        checks=causal(d,gs,clf,bundle,actor)
        cal=replay(d,gs['cal'],clf);attach(cal)
        rows=thresholds(cal,score(cal,bundle,actor),read(q/'results.json'))
        dump(f'freeze{seed}.json',dict(seed=seed,classifier=sha(q/'classifier.npz'),gate_sha=sha(O/f'gates{seed}.pt'),
            thresholds=rows,checks=checks,seconds=time.perf_counter()-start,source=sha(Path(__file__))))
        print(seed,'frozen',round(time.perf_counter()-start,2),flush=True)
    print('total fit/cal seconds',time.perf_counter()-tic)
if __name__=='__main__':fit()
