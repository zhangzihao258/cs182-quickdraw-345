"""Small causal progressive attention head. Course adaptation on frozen CNN features.
Run from course345. Only the original training data enter optimizer updates.
"""
from gates import *
import psutil,datetime
V=O/'progressive'
class Progressive(nn.Module):
    def __init__(self,multi):
        super().__init__()
        self.multi=multi
        self.proj=nn.Sequential(nn.Linear(512,48),nn.LayerNorm(48),nn.SiLU())
        self.att=nn.Linear(48,4)
        self.gate=nn.Linear(96,1)
        self.core=nn.Sequential(nn.Linear(96,96),nn.SiLU())
        self.out=nn.Linear(96,345)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,z,v):
        # Attention pooled over observed tokens 1..t and 1..ceil(t/2).
        # No positional encoding or scale uses the remaining length.
        h=self.proj(z)
        w=torch.sigmoid(self.att(h)).unsqueeze(-1)+1e-5
        c=((w*h.unflatten(-1,(4,12))).cumsum(1)/w.cumsum(1)).flatten(-2)
        def tower(a):
            f=torch.cat([h,a],dim=-1)
            return self.core(f),self.gate(f)
        a,u=tower(c)
        if self.multi:
            half=c[:,torch.arange(c.shape[1])//2]
            b,l=tower(half)
            # Shared linear classifier makes this equivalent to weighting the two residual logits.
            s=torch.sigmoid(l-u)
            a=a+s*(b-a)
        return v+self.out(a),a
def jobs(n,rng):
    order=np.argsort(n,kind='stable');lens,start,count=np.unique(n[order],return_index=True,return_counts=True)
    blocks=[]
    for ln,i,c in zip(lens,start,count):
        r=order[i:i+c].copy()
        if rng is not None:rng.shuffle(r)
        for sl in tr.batches(len(r),min(1024,max(1,8192//int(ln)))):
            blocks.append((r[sl],int(ln)))
    if rng is not None:rng.shuffle(blocks)
    return blocks
def tensors(d):
    return [torch.from_numpy(np.array(d[k],copy=True)) for k in ('z','v')]+[torch.tensor(d['y'].astype('i8'))]
def mini(z,v,off,r,ln):
    idx=torch.from_numpy(off[r,None]+np.arange(ln))
    return z[idx].float(),v[idx].float()
@torch.no_grad()
def check(net,z,v,n):
    off=n.cumsum()-n
    a,b=mini(z,v,off,np.flatnonzero(n>=8)[:96],8)
    net.eval()
    before=net(a,b)
    for k in (1,2,3,5,7):
        x=a.clone();y=b.clone();x[:,k:]=99;y[:,k:]=99
        for p,t in zip(before,net(x,y)):torch.testing.assert_close(p[:,:k],t[:,:k],rtol=0,atol=0)
    x=a.clone();y=b.clone();x[:-1]=99;y[:-1]=99
    for p,t in zip(before,net(x,y)):torch.testing.assert_close(p[-1],t[-1],rtol=0,atol=0)
    return 0.
def fit_one(t,n,multi,seed,epochs,cutoff):
    z,v,y=t;off=n.cumsum()-n
    torch.manual_seed(seed)
    tag=('multi' if multi else 'single')+str(seed)
    net=Progressive(multi)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    rng=np.random.default_rng(seed)
    start=time.perf_counter()
    for ep in range(epochs):
        net.train()
        loss_sum=0.;cnt=0
        for r,ln in jobs(n,rng):
            a,b=mini(z,v,off,r,ln)
            out,_=net(a,b)
            loss=nn.functional.cross_entropy(out.flatten(0,1),y[r].repeat_interleave(ln))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum+=float(loss.detach())*len(r)
            cnt+=len(r)
        assert cnt==483000 and np.isfinite(loss_sum)
        print(tag,ep+1,round(loss_sum/cnt,5),round(time.perf_counter()-start,2),flush=True)
        if time.time()>=cutoff:return False
    path=V/(tag+'.pt')
    torch.save(net.state_dict(),path)
    test=Progressive(multi)
    test.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    info=dict(tag=tag,seed=seed,epochs=epochs,seconds=time.perf_counter()-start,sha=sha(path),
        suffix99=check(test,z,v,n),source=sha(Path(__file__)),params=sum(x.numel() for x in net.parameters()))
    dump('progressive/'+tag+'.json',info)
    return True
def run():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    V.mkdir(exist_ok=True)
    cutoff=datetime.datetime(2026,12,31,2,23).timestamp()
    assert time.time()<cutoff
    d,m=tr.load_data(D/'train','train','all')
    assert m==read(D/'run5511'/'spn'/'results.json')['cache']['train']
    n=d['n'].astype('i8');t=tensors(d);del d
    print('loaded',len(n),int(n.sum()),flush=True)
    times=[]
    for seed in SEEDS:
        if times and time.time()+np.mean(times)*1.3>cutoff:break
        start=time.perf_counter()
        for multi in (True,False):
            if not fit_one(t,n,multi,seed,4,cutoff):return
        times.append(time.perf_counter()-start)
        print('pair',seed,round(times[-1],2),flush=True)
if __name__=='__main__':run()
