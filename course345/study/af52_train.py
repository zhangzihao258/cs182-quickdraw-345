"""A-F controlled scratch experiment. No pretrained checkpoints or global state shared between runs."""
from study.af52_plan import *
from study.fast_train import Data
from study import seq_fast as seq,vision_fast as vision
import torch,sys,math
from torch.nn import functional as F
def log(**r):print(json.dumps(r),flush=True)
def save(v,path):
    tmp=path.with_suffix('.inprogress');torch.save(v,tmp);tmp.replace(path)
def net_for(m,a):
    torch.manual_seed(SEED)
    if m=='transformer':
        net=seq.build_seq(m)
        if a in ('B_no_number','B_no_heading','B_no_both'):
            # xy, within-step dxdy, jump dxdy, unit dxdy, distance, start, end, order
            def remove(module,inputs):
                f=inputs[0].clone()
                if a in ('B_no_number','B_no_both'):f[:,:,11]=0
                if a in ('B_no_heading','B_no_both'):f[:,:,2:4]=0;f[:,:,6:8]=0
                return (f,)
            net.embed.register_forward_pre_hook(remove)
        return net
    net=vision.build_image(m,128)
    if a.startswith('B_'):
        # Same four-channel stem for every cell of the order x heading factorial.
        old=net[0][0];layer=torch.nn.Conv2d(4,64,3,2,1,bias=False)
        with torch.no_grad():
            layer.weight.zero_();layer.weight[:,0]=old.weight.sum(1)
        net[0][0]=layer
    return net.to(memory_format=torch.channels_last)
def permute(x,l,seed):
    # Sort stroke blocks by random keys, never reverse points inside a stroke.
    j=torch.arange(x.shape[1],device=x.device)[None,:]
    valid=j<l[:,None];ends=(x[:,:,2]>0)&valid
    ordinal=ends.long().cumsum(1)-ends.long()
    g=torch.Generator(device=x.device).manual_seed(seed)
    order=torch.rand(x.shape[:2],device=x.device,generator=g).gather(1,ordinal.clamp_max(x.shape[1]-1))
    idx=torch.where(valid,order,2.).argsort(dim=1,stable=True)
    return x.gather(1,idx[:,:,None].expand(-1,-1,3))
def planes(x,l,a):
    # Same visible bounding box as the 128px grayscale renderer. Stroke
    # ordinal and unit heading sampled at genuine visible vertices only.
    feat,valid=seq.point_features(x,l)
    xy=(feat[:,:,:2]*56+63.5).round().long().clamp(0,127)
    index=xy[:,:,1]*128+xy[:,:,0]
    v=torch.cat([valid[:,:,None].float(),feat[:,:,11:],feat[:,:,6:8]],2).transpose(1,2)
    h=x.new_zeros(len(x),4,128*128)
    h.scatter_add_(2,index[:,None].expand_as(v),v)
    h=F.avg_pool2d(h.reshape(-1,4,128,128),5,1,2,divisor_override=1)
    out=h[:,1:]/h[:,:1].clamp_min(1.)
    if a not in ('B_order','B_both'):out[:,0]=0
    if a not in ('B_heading','B_both'):out[:,1:]=0
    return out
class Stream:
    def __init__(self,m,a,split):
        self.m=m;self.a=a;self.seq=m=='transformer'
        self.data=Data(split,self.seq,128)
        self.extra=Data(split,True,128) if not self.seq and a.startswith('B_') else None
        if self.extra:assert np.array_equal(self.data.ids,self.extra.ids)
        self.n=self.data.n
    def make(self,r,t,train,seed):
        if self.seq:
            x,l=self.data.make(r,t,train,False)
            if self.a=='B_permute':x=permute(x,l,seed)
            return x,l
        if not self.extra:return self.data.make(r,t,train,False)
        x=self.data.make(r,t,False)[0][:,:1]
        u,l=self.extra.make(r,t,False)
        x=torch.cat([x,planes(u,l,self.a)],1)
        if train:
            a,b,c,d,e,f=torch.rand(6,len(x),device=x.device)*2-1
            theta=torch.stack([1+.11*a,.15*b+.05*c,.085*d,-.15*b,1+.11*e,.085*f],1).view(-1,2,3)
            x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False)
            # Transform heading by the inverse affine linear part.
            h=x[:,2:];v=torch.linalg.inv(theta[:,:,:2])@h.flatten(2)
            x[:,2:]=(F.normalize(v,dim=1,eps=1.e-7)*h.flatten(2).norm(dim=1,keepdim=True)).reshape_as(h)
        return (x.contiguous(memory_format=torch.channels_last),)
    def batches(self,r,t,train,epoch):
        if not self.seq:
            for i in range(0,len(r),BS):yield [np.arange(i,min(i+BS,len(r)))]
            return
        length=self.data.b[self.data.first[r]+t]-self.data.start[r]
        paired=train and self.a=='F'
        u=2 if paired else 1
        lens=length.reshape(-1,u).max(1)
        # Bucket for throughput only; accumulated microbatches still give exactly BS views/update.
        buckets=np.searchsorted([16,32,48,64,96,128,192,256,384,512],lens)
        order=np.argsort(buckets,kind='stable')
        ix=(order[:,None]*u+np.arange(u)).ravel()
        steps=[ix[i:i+BS] for i in range(0,len(r),BS)]
        if train:np.random.default_rng(9100+epoch).shuffle(steps)
        for j in steps:
            limit=max(u,(24576//int(length[j].max())//u)*u)
            yield [j[i:i+limit] for i in range(0,len(j),limit)]
def code():
    return {k:sha(Path('study')/(k+'.py')) for k in ['af52_plan','af52_train','fast_train','seq_fast','vision_fast']}
def gpu_read():
    import subprocess
    while True:
        u,mem=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=12).split(','))
        if mem<35000:return u
        time.sleep(25)
class Yield:
    # Single shared worker. Leave time for existing jobs when the device is busy.
    def __init__(self):
        self.busy=gpu_read()>=50;self.tick=self.checked=time.monotonic()
    def step(self,i):
        if self.busy and i%4==0:
            torch.cuda.synchronize()
            time.sleep(min(5.,(time.monotonic()-self.tick)*7.))
            self.tick=time.monotonic()
        if time.monotonic()-self.checked>45:
            torch.cuda.synchronize();time.sleep(2)
            self.busy=gpu_read()>=50
            self.tick=self.checked=time.monotonic()
            log(shared_gpu=self.busy)
def train(m,a,d,until):
    info=read(ROOT/'prepared.json')
    assert info['plan']==sha(ROOT/'plan.json') and read(ROOT/'plan.json')['code']==sha(Path('study/af52_plan.py'))
    net=net_for(m,a).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025,fused=True)
    spec=dict(code=code(),plan=info['plan'],model=m,arm=a,seed=SEED,batch=BS,epochs=EPOCHS,lr=.002,weight_decay=.025,label_smoothing=.03)
    path=d/'state.pt';history=[];partial=None
    if (d/'config.json').exists():assert read(d/'config.json')==spec
    else:write(spec,d/'config.json')
    if path.exists():
        z=torch.load(path,map_location='cpu',weights_only=True);assert z['spec']==spec
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);history=z['history'];partial=z.get('partial');del z
        write(history,d/'history.json')
    tr=Stream(m,a,'train');assert len(tr.n)==N
    net.train();pace=Yield()
    for epoch in range(len(history)+1,max(1,until)+1):
        torch.manual_seed(42+epoch);start=time.time()
        r,t=schedule(tr.n,a,epoch);sig=signature(r,t)
        assert sig==info['hist'][a.split('_')[0]][epoch-1]['sha']
        seen=0;losses=torch.zeros((),device='cuda')
        begin=0;elapsed=0.
        if partial:
            assert epoch==1 and partial['sig']==sig
            seen=partial['seen'];begin=seen//BS;elapsed=partial['elapsed'];losses.fill_(partial['losses'])
            torch.cuda.set_rng_state(partial['cuda']);torch.set_rng_state(partial['cpu'])
            partial=None
        for step,sub in enumerate(tr.batches(r,t,True,epoch)):
            if step<begin:continue
            frac=(epoch-1+step/(N//BS))/EPOCHS
            lr=.002*(.12+.88*frac/.08 if frac<.08 else .015+.985*(1+math.cos(math.pi*(frac-.08)/.92))*.5)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            for j in sub:
                x=tr.make(r[j],t[j],True,epoch*100000+step)
                y=torch.as_tensor(tr.data.y[r[j]],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=net(*x);loss=F.cross_entropy(pred,y,label_smoothing=.03,reduction='sum')/BS
                loss.backward();losses+=loss.detach()*BS;seen+=len(j)
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            assert seen==(step+1)*BS
            pace.step(step+1)
            if until==0 and step==11:
                assert torch.isfinite(losses)
                progress=dict(seen=seen,sig=sig,elapsed=elapsed+time.time()-start,losses=float(losses))
                save(dict(spec=spec,history=history,net=net.state_dict(),opt=opt.state_dict(),
                   partial=dict(progress,cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state())),path)
                write(dict(progress,steps=step+1,mean_loss=float(losses)/seen),d/'started.json')
                log(started=True,epoch=epoch,step=step+1,views=seen,loss=float(losses)/seen)
                return
            if step in (0,49) or (step+1)%400==0:
                log(epoch=epoch,step=step+1,seen=seen,loss=float(losses)/seen,seconds=time.time()-start,MB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(losses)
        assert seen==N and step+1==N//BS and torch.isfinite(losses)
        rec=dict(epoch=epoch,views=seen,steps=step+1,loss=float(losses)/N,seconds=elapsed+time.time()-start,signature=sig,
                full=int((t==tr.n[r]).sum()),mean=float(t.mean()))
        history.append(rec)
        save(dict(spec=spec,history=history,net=net.state_dict(),opt=opt.state_dict()),path)
        write(history,d/'history.json');log(**rec)
    if until==EPOCHS:
        save(net.state_dict(),d/'model.pt')
        write(dict(model=sha(d/'model.pt'),history=sha(d/'history.json'),config=sha(d/'config.json')),d/'trained.json')
@torch.inference_mode()
def infer(m,a,d,split):
    assert sha(d/'model.pt')==read(d/'trained.json')['model']
    if split=='test':assert read(d/'frozen.json')['model']==sha(d/'model.pt')
    net=net_for(m,a);net.load_state_dict(torch.load(d/'model.pt',weights_only=True,map_location='cpu'));net.cuda().eval()
    tr=Stream(m,a,split);rows=np.repeat(np.arange(len(tr.n)),tr.n)
    t=np.arange(len(rows))-tr.data.first[rows]+1
    top=np.empty((len(t),5),dtype=np.int16);p=np.empty((len(t),5),dtype=np.float32)
    for i,sub in enumerate(tr.batches(rows,t,False,0)):
        for j in sub:
            x=tr.make(rows[j],t[j],False,840000+i)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(*x)
            v,c=z.float().softmax(1).topk(5);top[j]=c.cpu().numpy();p[j]=v.cpu().numpy()
    assert np.isfinite(p).all() and np.all((top>=0)&(top<345))
    tmp=d/(split+'.tmp.npz');np.savez(tmp,n=tr.n,ids=tr.data.ids,y=tr.data.y,top=top,prob=p)
    tmp.replace(d/(split+'.npz'));log(split=split,prefixes=len(t))
if __name__=='__main__':
    m,a,task=sys.argv[1:];assert (m,a) in JOBS
    d=ROOT/m/a;d.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.27)
    if task in ('val','test'):infer(m,a,d,task)
    else:train(m,a,d,int(task))
