"""Use the previous score-to-accuracy calibration verbatim. On the same frozen
classifier also compare current-only vs historical correctness estimates."""
from study.af52_plan import *
import torch,sys
from torch import nn
Q=.8
def position(n):
    return np.arange(n.sum())-np.repeat(n.cumsum()-n,n)+1
def stage(t):
    return np.searchsorted([1,2,3,4,5,8],t)
def curve(x,y):
    # Up to 64 equal-count bins. Never split identical scores.
    x=np.asarray(x,float);y=np.asarray(y,float)
    cuts=np.unique(np.quantile(x,np.arange(1,64)/64))
    g=np.searchsorted(cuts,x)
    n=np.bincount(g);sx=np.bincount(g,weights=x);sy=np.bincount(g,weights=y)
    blocks=[]
    for i in np.flatnonzero(n):
        blocks.append([sx[i]/n[i],sx[i]/n[i],sy[i],float(n[i])])
        while len(blocks)>1 and blocks[-2][2]*blocks[-1][3]>blocks[-1][2]*blocks[-2][3]:
            a,b=blocks[-2:];blocks[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
    xp=[];yp=[]
    for a,b,s,w in blocks:
        xp.append(float(a));yp.append(float(s/w))
        if b>a:xp.append(float(b));yp.append(float(s/w))
    assert (np.diff(xp)>0).all() and (np.diff(yp)>=-1e-12).all()
    return dict(x=xp,y=yp,count=int(len(x)))
def fit(p,ok,g):
    return {'global':curve(p,ok),'stroke':[curve(p[g==i],ok[g==i]) for i in range(7)]}
def transform(p,g,m,method):
    if method=='raw':return p
    if method=='global':return np.interp(p,m['global']['x'],m['global']['y'])
    a=np.empty(len(p),float)
    for i,c in enumerate(m['stroke']):
        sel=g==i;a[sel]=np.interp(p[sel],c['x'],c['y'])
    return a
def calibration(p,ok):
    idx=np.minimum((p*15).astype(int),14)
    bias=np.bincount(idx,weights=p.astype(float)-ok,minlength=15)
    return float(abs(bias).sum()/len(p)),float(((p.astype(float)-ok)**2).mean())
def stop(n,confidence,threshold):
    """Return flattened stop indices and natural crossings, including on the last lift."""
    n=np.asarray(n,dtype=np.int64);p=np.asarray(confidence)
    if n.ndim!=1 or not len(n) or np.any(n<1) or p.shape!=(int(n.sum()),):raise ValueError('Invalid lengths')
    if not 0<=threshold<=1 or not np.all((p>=0)&(p<=1)):raise ValueError('Invalid probability')
    end=n.cumsum()-1;start=end+1-n
    hit=p>=threshold
    index=np.minimum(np.minimum.reduceat(np.where(hit,np.arange(len(p)),len(p)),start),end)
    return index,hit[index]

def evaluate(n,y,label,conf,q):
    j,cross=stop(n,conf,q);start=n.cumsum()-n;t=j-start+1
    hit=label[j]==y;early=t<n;last=cross&~early;fallback=~cross
    assert (t>=1).all() and (t<=n).all() and not (early&fallback).any()
    assert (conf[j][cross]>=q).all() and (conf[j][fallback]<q).all()
    acc=lambda mask:float(hit[mask].mean()) if mask.any() else None
    tm=lambda mask:float(t[mask].mean()) if mask.any() else None
    r=dict(threshold=q,drawings=len(n),correct=int(hit.sum()),accuracy=float(hit.mean()),
           mean_strokes=float(t.mean()),median_strokes=float(np.median(t)),p90_strokes=float(np.percentile(t,90)),
           mean_saved=float((n-t).mean()),cross_rate=float(cross.mean()),cross_accuracy=acc(cross),
           cross_mean_strokes=tm(cross),cross_mean_confidence=float(conf[j][cross].mean()) if cross.any() else None,
           early_rate=float(early.mean()),early_accuracy=acc(early),early_mean_strokes=tm(early),
           early_correct_all=float((early&hit).mean()),early_wrong_all=float((early&~hit).mean()),
           last_cross_rate=float(last.mean()),last_cross_accuracy=acc(last),
           fallback_rate=float(fallback.mean()),fallback_accuracy=acc(fallback),fallback_mean_strokes=tm(fallback),
           cross_correct_by3_all=float(((t<=3)&hit&cross).mean()),full_accuracy=float((label[start+n-1]==y).mean()))
    return r,t,hit,cross,j


def load(f):
    with np.load(f) as z:d={k:z[k] for k in ('n','ids','y','top','prob')}
    n=d['n'].astype('int64');d['n']=n
    assert len(np.unique(d['ids']))==len(n)==103500
    assert (np.bincount(d['y'])==300).all() and np.isfinite(d['prob']).all()
    assert np.all(np.diff(d['prob'],axis=1)<=0)
    assert d['top'].shape==d['prob'].shape==(n.sum(),5)
    return d
def subset(d,j):
    n=d['n'];s=n.cumsum()-n
    sub={k:d[k][j] for k in ['ids','n','y']}
    u=np.repeat(s[j],n[j])+position(n[j])-1
    for k in ('top','prob'):sub[k]=d[k][u]
    return sub
def features(t,c,p):
    j=np.arange(len(t))-(t>1)
    cur=np.column_stack([p,p.sum(1),p[:,0]-p[:,1],np.log1p(t)])
    # Only the preceding visible prediction is read. The first step has zero history.
    prev=np.column_stack([p[j],p[j,0]-p[j,1],c[:,0]==c[j,0],
         (p[j]*(c[j]==c[:,:1])).sum(1),(p*(c==c[j,:1])).sum(1),p[:,0]-p[j,0]])
    prev[t==1]=0
    return np.column_stack([cur,prev]).astype('f')
def tensors(d):
    t=position(d['n']);p=d['prob'];c=d['top']
    x=features(t,c,p)
    hit=c[:,0]==np.repeat(d['y'],d['n'])
    return x,t,hit
def network():
    return nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
def learn(d):
    x,t,hit=tensors(d);target=torch.from_numpy(hit.astype('f'))
    mu=x.mean(0,dtype='d');sd=x.std(0,dtype='d').clip(.005)
    x=((x-mu)/sd).astype('f')
    state=dict(mu=mu.tolist(),sd=sd.tolist(),nets={})
    for name in ['current','history','shuffled']:
        z=x.copy()
        if name=='current':z[:,8:]=0.
        if name=='shuffled':
            rng=np.random.default_rng(52313)
            for step in np.unique(t):
                ix=np.flatnonzero(t==step)
                z[ix,8:]=x[rng.permutation(ix),8:]
        z=torch.from_numpy(z)
        state['nets'][name]=[]
        for seed in [52,73]:
            torch.manual_seed(seed);net=network();opt=torch.optim.AdamW(net.parameters(),lr=.004)
            for epoch in range(8):
                for j in torch.randperm(len(z)).split(2048):
                    loss=nn.functional.binary_cross_entropy_with_logits(net(z[j])[:,0],target[j])
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            state['nets'][name].append(net.state_dict())
    return state
@torch.no_grad()
def scores(d,state):
    x,t,ok=tensors(d)
    a={'direct':d['prob'][:,0]}
    x=((x-np.asarray(state['mu']))/np.asarray(state['sd'])).astype('f')
    for key,weights in state['nets'].items():
        z=torch.from_numpy(x.copy())
        if key=='current':z[:,8:]=0
        vals=[]
        for w in weights:
            model=network();model.load_state_dict(w)
            vals.append(torch.cat([model(v)[:,0].sigmoid() for v in z.split(8192)]).numpy())
        a[key]=np.mean(vals,axis=0)
    return a,t,ok
def measure(d,params,state):
    scores0,t,ok=scores(d,state);n=d['n'];s=n.cumsum()-n
    out=dict(ids=d['ids'],n=n,y=d['y'],pred=d['top'][:,0],conf=d['prob'][:,0])
    metrics={};g=stage(t)
    for k,v in scores0.items():
        p=transform(v,g,params[k],'stroke')
        row,b,h,c,j=evaluate(n,d['y'],d['top'][:,0],p,Q)
        # independent verification against counts before and after the crossing
        assert (p[t<np.repeat(b,n)]<Q).all() and (b[~c]==n[~c]).all()
        out[k+'_t']=b.astype('int16');out[k+'_p']=p.astype('d')
        row['ece']=calibration(p,ok)[0];row['fixed3']=float(ok[s+np.minimum(n,3)-1].mean())
        row['first']=float(ok[s].mean());row['full_mean']=float(n.mean())
        row['correct_early']=int((h&(b<n)).sum())
        metrics[k]=row
    return out,metrics
def freeze(d):
    start=time.time();v=load(d/'val.npz')
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    train,hold,cal=[subset(v,j.ravel()) for j in (order[:,:150],order[:,150:230],order[:,230:])]
    state=learn(train);scores0,t,ok=scores(cal,state)
    params={k:fit(p,ok,stage(t)) for k,p in scores0.items()}
    _,metrics=measure(hold,params,state)
    torch.save(state,d/'heads.pt')
    write(dict(code=sha(Path(__file__)),q=Q,primary='direct',params=params,validation=metrics,
        sizes=[len(z['n']) for z in [train,hold,cal]],seconds=time.time()-start,model=sha(d/'model.pt'),
        heads=sha(d/'heads.pt'),val=sha(d/'val.npz'),plan=sha(ROOT/'plan.json')),d/'frozen.json')
    print('frozen',metrics['direct'],flush=True)
def score(d):
    start=time.time();f=read(d/'frozen.json')
    assert f['heads']==sha(d/'heads.pt') and f['model']==sha(d/'model.pt') and f['code']==sha(Path(__file__))
    assert f['val']==sha(d/'val.npz') and f['q']==Q and f['plan']==sha(ROOT/'plan.json')
    test=load(d/'test.npz')
    assert not np.intersect1d(test['ids'],np.load(d/'val.npz')['ids']).size
    state=torch.load(d/'heads.pt',map_location='cpu',weights_only=True)
    out,metrics=measure(test,f['params'],state)
    np.savez_compressed(d/'trace.npz',**out)
    write(dict(metrics=metrics,seconds=time.time()-start,frozen=sha(d/'frozen.json'),test=sha(d/'test.npz'),
         trace=sha(d/'trace.npz')),d/'results.json')
    print('test',metrics['direct'],flush=True)
def pilot(m):
    # Explicitly separate prior 50-epoch results, never a substitute for A-F.
    import os
    base=Path('runs')/m
    dst=ROOT/'old50'/m;dst.mkdir(exist_ok=True,parents=True)
    for k in ['model.pt','val.npz','test.npz']:
        if not (dst/k).exists():(dst/k).symlink_to((base/k).resolve())
        assert (dst/k).resolve()==(base/k).resolve()
    if not (dst/'frozen.json').exists():freeze(dst)
    if not (dst/'results.json').exists():score(dst)
if __name__=='__main__':
    torch.set_num_threads(2)
    m,a,mode=sys.argv[1:]
    if a=='old50':pilot(m)
    else:
        assert (m,a) in JOBS
        if mode=='freeze':freeze(ROOT/m/a)
        elif mode=='score':score(ROOT/m/a)
        else:raise ValueError(mode)
