"""CUDA trainer only. Compare against the kit, export weights in its NumPy layout."""
import json, time, argparse, hashlib, sys
from pathlib import Path
import numpy as np
from share_guard import pace
import torch
from torch import nn
from torch.nn import functional as F
from study import temporal51_bonus4 as tr, temporal51_bonus4_spn as sp
D=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
def tensor(a):
    return torch.as_tensor(a,device=dev)
def array(x): return x.detach().cpu().numpy()
def param(a): return nn.Parameter(tensor(a.copy()))
def write(p,a):
    with p.open('x') as f: json.dump(a,f,indent=2,allow_nan=False)
def dump(p,values):
    with p.open('xb') as f: np.savez(f,*[array(a) for a in values])
    with np.load(p) as f:
        result=[f[k] for k in f.files]
    assert all(np.isfinite(a).all() for a in result)
    return result
def opt(params,lr=.001,graph=False):
    ps=[p for p in params if p.requires_grad]
    groups=[dict(params=[p for p in ps if p.ndim>1],weight_decay=.0001),
            dict(params=[p for p in ps if p.ndim==1],weight_decay=0.)]
    return torch.optim.AdamW(groups,lr=lr,eps=1e-8,fused=dev=='cuda',capturable=graph)
def rel_init(seed):
    return tr.init([512,64],seed)+tr.init([194,128,345],seed+1,True)
def relation(p,z,v,mode,flag):
    W,b,V,c,H,e=p
    u=(z@W+b).relu()
    a,b0,d=u.unbind(1)
    zero=torch.zeros_like(a)
    h1,h2=a,b0
    prev=a
    if mode=='R1': h1=h2=d; prev=b0
    if mode=='R2': h1=h2=(a+b0)*.5
    if mode=='R4':
        h1=torch.where(flag[:,None],b0,a)
        h2=torch.where(flag[:,None],a,b0)
    left=torch.stack((zero,zero,h1),1)
    right=torch.stack((zero,prev,h2),1)
    mask=torch.cat((torch.zeros_like(u[:,:1,:2]),torch.stack((zero[:,0],zero[:,0]+1),1)[:,None],torch.ones_like(u[:,:1,:2])),1)
    feat=torch.cat((left,right,u,mask),2)
    return v+(feat@V+c).relu()@H+e
def rel_loss(score,y,n):
    w=n.clamp(max=3)
    valid=torch.arange(3,device=dev)[None,:]<w[:,None]
    ce=F.cross_entropy(score.flatten(0,1),y.repeat_interleave(3),reduction='none').view(-1,3)
    return ((ce*valid).sum(1)/w).mean()
def lstm_init(seed):
    p=tr.init([576,256],seed)+tr.init([64,345],seed+1,True)
    p[1][64:128]=1
    return p
def swap_go(x):
    # Kit: i,f,o,g. PyTorch: i,f,g,o. The permutation is its own inverse.
    i,f,a,b=x.chunk(4,dim=-1)
    return torch.cat((i,f,b,a),dim=-1)
class LSTM(nn.Module):
    def __init__(self,p):
        super().__init__()
        W,b,H,e=p
        self.l=nn.LSTM(512,64,batch_first=True,device=dev)
        with torch.no_grad():
            self.l.weight_ih_l0.copy_(swap_go(tensor(W[:512])).T)
            self.l.weight_hh_l0.copy_(swap_go(tensor(W[512:])).T)
            self.l.bias_ih_l0.copy_(swap_go(tensor(b)))
            self.l.bias_hh_l0.zero_().requires_grad_(False)
        self.H=param(H); self.e=param(e)
    def aligned(self,grad=False):
        def get(t):return t.grad if grad else t
        return [swap_go(torch.cat([get(self.l.weight_ih_l0).T,get(self.l.weight_hh_l0).T])),
                swap_go(get(self.l.bias_ih_l0)),get(self.H),get(self.e)]
    def forward(self,z,v):
        hidden,_=self.l(z)
        return v+hidden@self.H+self.e,hidden
def actor(p,x):
    w,b,u,c=p
    return (torch.tanh(x@w+b)@u+c).squeeze(-1)
def rollout(logit,draw,pred,y,owner,start,end,baseline):
    ix=torch.arange(len(draw),device=dev)
    stop=end.scatter_reduce(0,owner,torch.where(draw,ix,len(ix)),reduce='amin',include_self=True)
    reward=2.*(pred[stop]==y).double()-1.-.06*(stop-start)
    keep=(ix<=stop[owner]) & (ix<end[owner])
    grad=((logit.detach().sigmoid()-draw.float())*(reward-baseline)[owner]*keep/len(y)).float()
    return grad,reward,stop
def check():
    assert __debug__
    rng=np.random.default_rng(5511); errors={}
    def eq(k,x,y,atol=3e-5):
        a=array(x); np.testing.assert_allclose(a,y,atol=atol,rtol=1e-4)
        errors[k]=float(np.max(np.abs(a-y)))
    def rand(*shape):return rng.normal(0,.4,shape).astype('f')
    z=rand(12,3,512);v=rand(12,3,345); flag=rng.random(12)<.5
    n=np.tile([1,2,3,6],3);y=rng.integers(0,345,12)
    for mode in ('R1','R2','R3','R4'):
        q=rel_init(23); q[-2][:]=rand(128,345)*.1
        p=list(map(param,q))
        h,back=tr.relation(q,z,v,mode,flag)
        out=relation(p,tensor(z),tensor(v),mode,tensor(flag))
        eq(mode,out,h)
        i,t,w=tr.flat_pos(n)
        prob=tr.soft(h[i,t]); prob[np.arange(len(i)),y[i]]-=1
        d=np.zeros_like(h);d[i,t]=prob*w[:,None]
        grads=back(d)
        rel_loss(out,tensor(y).long(),tensor(n)).backward()
        for j,(x,g) in enumerate(zip(p,grads)):eq(mode+'grad'+str(j),x.grad,g,2e-6)
        tr.Adam(q).step(grads);opt(p).step()
        for j,(x,g) in enumerate(zip(p,q)):eq(mode+'update'+str(j),x,g,1e-4)
    q=lstm_init(51);q[2][:]=rand(64,345)*.1
    model=LSTM(q)
    h,s,back=sp.recurrent(q,z,v)
    out,states=model(tensor(z),tensor(v))
    eq('lstm',out,h);eq('states',states,s)
    grad=tr.soft(h).reshape(-1,345)
    grad[np.arange(36),np.repeat(y,3)]-=1
    grads=back(grad.reshape(h.shape)/36)
    F.cross_entropy(out.flatten(0,1),tensor(y).long().repeat_interleave(3)).backward()
    for j,(x,g) in enumerate(zip(model.aligned(True),grads)):eq('lstmgrad'+str(j),x,g,2e-6)
    tr.Adam(q).step(grads);opt(model.parameters()).step()
    for j,(x,g) in enumerate(zip(model.aligned(),q)):eq('lstmupdate'+str(j),x,g,1e-4)
    q=tr.init([66,32,1],71);p=list(map(param,q))
    end=n.cumsum()-1;start=end+1-n;owner=np.repeat(np.arange(len(n)),n)
    x=rand(len(owner),66); pr,back=sp.actor(q,x)
    logit=actor(p,tensor(x));eq('actor',logit.sigmoid(),pr)
    draw=rng.random(len(owner))<pr;pred=rng.integers(345,size=len(owner));pred[::2]=y[owner[::2]]
    stop=sp.first(draw,.5,start,end); ix=np.arange(len(owner))
    reward=2.*(pred[stop]==y)-1.-.06*(stop-start)
    mask=(ix<=stop[owner]) & (ix<end[owner])
    deriv=(pr-draw.astype('f'))*(reward-.35)[owner]*mask/len(n)
    g,re,st=rollout(logit,tensor(draw),tensor(pred),tensor(y),tensor(owner).long(),tensor(start).long(),tensor(end).long(),.35)
    eq('reward',re,reward);eq('step',st,stop);eq('policy',g,deriv)
    logit.backward(g)
    for j,(a,b) in enumerate(zip(p,back(deriv.astype('f')))):eq('actorgrad'+str(j),a.grad,b,2e-6)
    print('PASS',dev,max(errors.values()),flush=True)
    return errors

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    rec=json.loads((D/'stage2_receipt.json').read_bytes())
    assert rec['status']=='complete' and rec['weight_sha256']=='ccfbe08317b41b4acd48be4f352b2219405eaded27ca138932b1c89368bc3f0a'
    for split in ('train','val'):
        for k in ['manifest.json','index.npz','z.npy','v.npy']:
            assert sha(D/split/k)==rec['verified'][split]['sha256'][k]
    return rec
def dataset(split):
    with np.load(D/split/'index.npz') as f:
        d={k:f[k].astype(np.int64) for k in ['ids','n','y']}
    for k in 'zv':
        x=np.load(D/split/(k+'.npy'),mmap_mode='c')
        d[k]=torch.empty(x.shape,dtype=torch.float16,device=dev)
        for i in pace.batches(range(0,len(x),32768)):
            d[k][i:i+32768].copy_(torch.from_numpy(x[i:i+32768]))
    d['labels']=tensor(d['y'])
    return d
def fit_rows(d):
    path=D.parents[1]/'stage2_baseline/data/tune.ids'
    assert sha(path)=='4c5008781a2f8c16f7938cb3334bfbe9e2cc22003fed27dba7d473e794acf025'
    r=np.flatnonzero(np.isin(d['ids'],np.loadtxt(path,dtype=np.int64)))
    assert hashlib.sha256(d['ids'][r].astype('<i8').tobytes()).hexdigest()=='1ef297c34ed64700393b6d0d94b8abbafb47c62431ee839637e97f6deabea6aa'
    return r
def train_r(d,seed,out,epochs=8):
    pace.begin()
    lengths=tensor(d['n'])
    offsets=lengths.cumsum(0)-lengths
    steps=torch.arange(3,device=dev)[None,:]
    valid=steps<lengths[:,None]
    ix=offsets[:,None]+torch.minimum(steps,lengths[:,None]-1)
    z,v=[d[k][ix]*valid[:,:,None] for k in 'zv']
    pace.end()
    for mode in ['R1','R2','R3','R4']:
        p=list(map(param,rel_init(seed))); o=opt(p,graph=dev=='cuda')
        rng=np.random.default_rng(seed); perm=np.random.default_rng(seed+5)
        def step(r,flags):
            o.zero_grad(set_to_none=True)
            h=relation(p,z[r].float(),v[r].float(),mode,flags)
            loss=rel_loss(h,d['labels'][r],lengths[r])
            loss.backward();o.step()
            return loss.detach()
        graph=None
        for ep in range(epochs):
            order=tensor(rng.permutation(len(z))).long()
            flags=tensor(perm.random(len(z))<.5)
            total=torch.zeros((),device=dev);count=0
            for s in pace.batches(tr.batches(len(z),256)):
                r,f=order[s],flags[s]
                if dev=='cuda' and len(r)==256 and (ep or count>=6):
                    if graph is None:
                        rr=r.clone();ff=f.clone()
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                            loss=step(rr,ff)
                    rr.copy_(r);ff.copy_(f);graph.replay()
                    total+=loss
                else: total+=step(r,f)
                count+=1
                pace.save(mode,seed,ep,count,p,o,rng,perm.bit_generator.state)
            avg=float(total)/count; assert np.isfinite(avg)
            print(seed,mode,ep+1,avg,flush=True)
        dump(out/(mode+'.npz'),p)
        del graph
def train_s(d,val,seed,out,epochs=8,policy_epochs=16):
    net=LSTM(lstm_init(seed));o=opt(net.parameters());rng=np.random.default_rng(seed)
    for ep in range(epochs):
        total=torch.zeros((),device=dev)
        for batch,(r,j) in enumerate(pace.batches(sp.packed(d,np.arange(len(d['n'])),256,rng))):
            o.zero_grad(set_to_none=True)
            idx=tensor(j).long()
            h,_=net(d['z'][idx].float(),d['v'][idx].float())
            loss=F.cross_entropy(h.flatten(0,1),d['labels'][tensor(r).long()].repeat_interleave(j.shape[1]))
            loss.backward()
            # Exact clipping denominator and cap used by the NumPy reference.
            params=[a for a in net.parameters() if a.requires_grad]
            norm=torch.linalg.vector_norm(torch.stack([a.grad.norm() for a in params]))
            scale=(5./norm.clamp_min(1e-8)).clamp_max(1.)
            for a in params:a.grad.mul_(scale)
            o.step();total+=loss.detach()*len(r)
            pace.save("lstm",seed,ep,batch+1,net,o,rng)
        avg=float(total)/len(d['n']); assert np.isfinite(avg)
        print(seed,'LSTM',ep+1,avg,flush=True)
    clf=dump(out/'classifier.npz',net.aligned())
    net=LSTM(clf).eval().requires_grad_(False)
    rows=fit_rows(val); n=val['n'][rows]; starts=n.cumsum()-n
    pos=np.full(len(val['n']),-1);pos[rows]=np.arange(len(rows))
    x=torch.empty((int(n.sum()),66),device=dev);pred=torch.empty(len(x),dtype=torch.long,device=dev)
    with torch.no_grad():
        for r,j in pace.batches(sp.packed(val,rows,256)):
            idx=tensor(j).long()
            loc=tensor(starts[pos[r],None]+np.arange(j.shape[1])).long()
            h,state=net(val['z'][idx].float(),val['v'][idx].float())
            prob=h.softmax(-1); top=prob.topk(2).values
            x[loc]=torch.cat((state,top[:,:,:1],top[:,:,:1]-top[:,:,1:]),2)
            pred[loc]=h.argmax(-1)
    q=tr.init([66,32,1],seed+100,True);q[-1][:]=-1.
    p=list(map(param,q));o=opt(p,.003)
    rng=np.random.default_rng(seed+100);baseline=torch.zeros((),device=dev,dtype=torch.float64)
    for ep in range(policy_epochs):
        order=rng.permutation(len(n))
        for sl in pace.batches(tr.batches(len(n),256)):
            rr=order[sl];count=n[rr];end=count.cumsum()-1;start=end-count+1
            owner=np.repeat(np.arange(len(rr)),count)
            j=np.arange(len(owner))-start[owner]+starts[rr][owner]
            rand=tensor(rng.random(len(j)))
            idx=tensor(j).long();o.zero_grad(set_to_none=True)
            logit=actor(p,x[idx])
            draw=rand<logit.detach().sigmoid()
            g,reward,_=rollout(logit,draw,pred[idx],val['labels'][tensor(rows[rr]).long()],
                             tensor(owner).long(),tensor(start).long(),tensor(end).long(),baseline)
            if count.max()>1:
                logit.backward(g);o.step()
            baseline=.95*baseline+.05*reward.mean()
            pace.save("actor",seed,ep,sl.stop,p,o,rng,baseline)
        print(seed,'policy',ep+1,float(baseline),flush=True)
    dump(out/'actor.npz',p)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','trn','spn'])
    a=ap.parse_args()
    if dev=='cuda':
        torch.cuda.set_per_process_memory_fraction(9*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert dev=='cuda'
    pace.begin()
    errors=check()
    pace.end()
    if a.mode=='check':return
    assert dev=='cuda' and 'L40S' in torch.cuda.get_device_name()
    assert (OUT/'cuda_verified.json').is_file()
    d=dataset('train')
    val=dataset('val') if a.mode=='spn' else None
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        for seed in [5512,5513]:
            folder=OUT/f'run{seed}'/a.mode; folder.mkdir(parents=True)
            tic=time.perf_counter()
            if a.mode=='trn':train_r(d,seed,folder)
            else:train_s(d,val,seed,folder)
            torch.cuda.synchronize()
            pace.context=None
            info=dict(seed=seed,mode=a.mode,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                seconds=time.perf_counter()-tic,peak_allocated=torch.cuda.max_memory_allocated(),
                duty_active_s=pace.active,duty_sleep_s=pace.sleep,checks=errors,trainer_sha=sha(Path(__file__)),epochs=8,batch=256,tf32=False,
                policy_epochs=16 if a.mode=='spn' else None,cost=.06 if a.mode=='spn' else None,
                files={p.name:sha(p) for p in folder.glob('*.npz')})
            write(folder/'done.json',info)
            print(seed,a.mode,'done',info['seconds'],flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        pace.preserve()
        raise
