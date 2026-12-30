"""Frozen Task 4 LSTM. Evaluate only after all three seeds finish fitting/calibration."""
from pathlib import Path
import sys
E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parent))
from gates import *
sys.path.insert(0,str(D))
import prepare
from evaluate import stats
def geometry(xy,size):
    # B x L lengths; each row is an independent replay. No final-frame normalization.
    pts=xy.astype('d');sz=size.ravel()
    start=sz.cumsum()-sz
    delta=np.diff(pts,axis=0,prepend=pts[:1]);delta[start]=0
    dist=np.linalg.norm(delta,axis=1)
    path=np.add.reduceat(dist,start).reshape(size.shape)
    chord=np.linalg.norm(pts[start+sz-1]-pts[start],axis=1).reshape(size.shape)
    lo=np.minimum.reduceat(pts,start,axis=0).reshape(*size.shape,2)
    hi=np.maximum.reduceat(pts,start,axis=0).reshape(*size.shape,2)
    low=np.minimum.accumulate(lo,axis=1);high=np.maximum.accumulate(hi,axis=1)
    w,h=(high-low).transpose(2,0,1)
    norm=np.hypot(w,h);safe=lambda x:np.where(x>0,x,1)
    diag=safe(norm)
    prev=lambda x:np.pad(x[:,:-1],((0,0),(1,0)))
    center=(lo+hi)*.5
    u,v=((center-(low+high)*.5)/diag[...,None]).transpose(2,0,1)
    reach=np.linalg.norm(hi-lo,axis=2)
    lengths=path.cumsum(1)
    dx,dy=((pts[start+sz-1]-pts[start]).reshape(*size.shape,2)/diag[...,None]).transpose(2,0,1)
    return np.stack([w/diag,h/diag,u,v,reach/diag,prev(norm)/diag,
          path/diag,chord/diag,chord/safe(path),lengths/diag,path/safe(lengths),
          dx,dy,prev(path)/diag,prev(reach)/diag,reach/safe(path)],axis=-1).astype('f')
def make_geom(a,role):
    rows=np.flatnonzero(a['role']==role)
    n=a['n'][rows].astype(int)
    out=np.empty((int(n.sum()),16),'f')
    st=n.cumsum()-n
    for l in np.unique(n):
        idx=np.flatnonzero(n==l)
        for sl in tr.batches(len(idx),512):
            ix=idx[sl];orig=rows[ix];t=np.arange(l)
            si=a['st'][orig,None]+t
            sizes=a['sizes'][si].astype(int);ns=sizes.ravel()
            # Concatenate only these strokes; segment starts are reset in geometry().
            pos=np.arange(ns.sum())+np.repeat(a['ptr'][si].ravel()-(ns.cumsum()-ns),ns)
            out[st[ix,None]+t]=geometry(a['xy'][pos],sizes)
    assert np.isfinite(out).all()
    return a['ids'][rows],out
def features(r,geo):
    h=r['features']
    return {'Scalar':h[:,:16],'Shape':np.column_stack((h[:,:16],geo))}
def train_head(x,y,seed):
    torch.manual_seed(seed)
    mu=x.mean(0,dtype='d').astype('f');sd=x.std(0,dtype='d').astype('f').clip(.0001)
    X=torch.tensor(np.clip((x-mu)/sd,-6,6))
    Y=torch.tensor(y,dtype=torch.float32)
    net=model(x.shape[1],Y.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    for _ in range(8):
        for ix in torch.randperm(len(Y)).split(1024):
            o=net(X[ix]);b=Y[ix]
            loss=(o[:,::2]-b[:,::2]).square().mean()+.05*(1+nn.functional.softplus(o[:,1::2])-b[:,1::2]).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return torch.tensor(mu),torch.tensor(sd),net.state_dict()
def new_models(seed,r,g):
    x=features(r,g);y,live=targets(r)
    hit=(r['pred']==np.repeat(r['y'],r['n'])).astype('f')
    gain=np.diff(hit,append=0)[live]
    y1=np.column_stack([gain,np.ones_like(gain)])
    heads={}
    for key,feat in x.items():
        heads[key]=train_head(feat[live],y[live,2:],seed)
    heads['OneStep']=train_head(x['Shape'][live],y1,seed)
    torch.save(heads,E/f'model{seed}.pt')
def restore(seed):
    pack=torch.load(E/f'model{seed}.pt',map_location='cpu',weights_only=True)
    nets={}
    for name,(mu,sd,state) in pack.items():
        n=model(len(mu),len(state['4.bias']));n.load_state_dict(state)
        nets[name]=(mu,sd,n.eval())
    return nets
@torch.no_grad()
def scores(r,g,net):
    x=features(r,g)
    out={}
    for key,(mu,sd,m) in net.items():
        z=torch.tensor(x['Shape' if key=='OneStep' else key])
        v=m(((z-mu)/sd).clamp(-6,6))
        score=-v[:,::2]/(1+nn.functional.softplus(v[:,1::2]))
        out[key]=score[:,0].double().numpy() if key=='OneStep' else score.double().numpy()
    out['Anchored']=out['Shape']+.25*r['mori'][:,None]
    assert all(np.isfinite(v).all() for v in out.values())
    return out
def frozen(seed):
    p=D/f'run{seed}'/'spn'
    old=read(O/f'freeze{seed}.json')
    assert old['classifier']==sha(p/'classifier.npz') and old['gate_sha']==sha(O/f'gates{seed}.pt')
    return load(p/'classifier.npz'),old
def make(d,gs,part,clf,geom):
    r=replay(d,gs[part],clf);attach(r)
    np.testing.assert_array_equal(geom[0],r['ids'])
    return r
def test(a,d,gs,net,clf):
    ii=np.flatnonzero((a['role']==0)&(a['n']>=8))[:96]
    idx=gs['fit'][np.flatnonzero(d['n'][gs['fit']]>=8)[:96]]
    assert np.array_equal(a['ids'][ii],d['ids'][idx])
    sub=(d['n'].cumsum()-d['n'])[idx,None]+np.arange(8)
    z,v=[d[t][sub].astype('f') for t in 'zv']
    vdraw=[prepare.drawing(a,i)[:8] for i in ii]
    def run(z,v,draws):
        sizes=np.array([[len(s) for s in sk] for sk in draws])
        geo=geometry(np.concatenate([s for sk in draws for s in sk]),sizes).reshape(-1,16)
        x,p=sp.observe(clf,z,v)
        r=dict(x=x.reshape(-1,x.shape[-1]),pred=p.ravel(),start=np.arange(len(ii))*8,n=np.full(len(ii),8))
        attach(r)
        return np.column_stack([geo,*scores(r,geo,net).values()]).reshape(len(ii),8,-1)
    old=run(z,v,vdraw)
    for k in [1,2,3,5,7]:
        c=z.copy();b=v.copy();c[:,k:]=99;b[:,k:]=99
        draws=[sk[:k]+[np.full_like(s,99) for s in sk[k:]] for sk in vdraw]
        np.testing.assert_array_equal(old[:,:k],run(c,b,draws)[:,:k])
    c=z.copy();b=v.copy();c[:-1]=99;b[:-1]=99
    np.testing.assert_array_equal(old[-1],run(c,b,vdraw[::-1][:-1]+vdraw[-1:])[-1])
    return dict(suffix99=0.,reset=True,drawings=len(ii))
def dumpx(name,obj):(E/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def fitx():
    tic=time.perf_counter();d,gs=data();a=prepare.verify()
    fit=make_geom(a,0);cal=make_geom(a,2)
    print('inputs',fit[1].shape,cal[1].shape,flush=True)
    for seed in SEEDS:
        clf,old=frozen(seed)
        r=make(d,gs,'fit',clf,fit);new_models(seed,r,fit[1]);del r
        net=restore(seed)
        checks=test(a,d,gs,net,clf)
        rc=make(d,gs,'cal',clf,cal)
        q=thresholds(rc,scores(rc,cal[1],net),None)
        dumpx(f'freeze{seed}.json',dict(seed=seed,thresholds=q,model=sha(E/f'model{seed}.pt'),
            old=sha(O/f'freeze{seed}.json'),code=sha(Path(__file__)),checks=checks))
        print(seed,checks,'cumulative seconds',round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':fitx()
