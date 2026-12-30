"""Two CPU experiments for cached Track A prefixes. NumPy only. See README.
TRN-inspired window head and ECG-inspired snippet policy (separate module), not reproductions.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np


def check(ok, msg):
    if not ok: raise ValueError(msg)

def soft(x):
    a=np.exp(x-x.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)

def batches(n,b=512):
    for i in range(0,n,b): yield slice(i,min(i+b,n))

def flat_pos(n):
    # Offline valid-prefix indices, each sketch receives equal total loss weight.
    n=np.minimum(n,3)
    i,t=np.nonzero(np.arange(3)<n[:,None])
    return i,t,(1/(n[i]*float(len(n)))).astype('f')

def init(dims,seed,zero_last=False):
    r=np.random.default_rng(seed); p=[]
    for a,b in zip(dims,dims[1:]):
        p.extend([(r.normal(size=(a,b))*np.sqrt(2/(a+b))).astype('f'),np.zeros(b,'f')])
    if zero_last: p[-2].fill(0)
    return p

class Adam:
    def __init__(self,p,lr=.001):
        self.p=p; self.lr=lr; self.k=0
        self.m=[np.zeros_like(a) for a in p]; self.v=[a.copy() for a in self.m]
    def step(self,g):
        self.k+=1
        for a,m,v,grad in zip(self.p,self.m,self.v,g):
            m*=.9; m+=.1*grad; v*=.999; v+=.001*grad**2
            if a.ndim>1: a*=1-self.lr*.0001
            a-=self.lr*(m/(1-.9**self.k))/(np.sqrt(v/(1-.999**self.k))+1e-8)

def relation(p,z,base,mode,shuffle=None):
    """z: [B,3,D]. Each output depends on its own prefix only, without lengths."""
    W,b,V,c,H,e=p; B=len(z)
    u=np.maximum(0,z@W+b)
    # For each output time, select two history slots using a time-triangular matrix.
    mat=np.zeros((B,3,2,3),dtype=z.dtype)
    mat[:,1,1,0]=1; mat[:,2,0,0]=1; mat[:,2,1,1]=1
    if mode=='R1':
        mat.fill(0); mat[:,1,1,1]=1; mat[:,2,:,2]=1
    elif mode=='R2': mat[:,2,:,:2]=.5
    elif mode=='R4':
        check(shuffle is not None,'R4 requires independent permutation flags')
        mat[shuffle,2]=mat[shuffle,2,::-1].copy()
    else: check(mode=='R3','invalid arm')
    hist=mat.reshape(B,6,3)@u
    x=np.concatenate((hist.reshape(B,3,-1),u,mat.sum(-1)),axis=-1).reshape(B*3,-1)
    h=np.maximum(0,x@V+c)
    def backward(d):
        d=d.reshape(B*3,-1)
        dh=(d@H.T)*(h>0)
        dx=(dh@V.T).reshape(B,3,-1)
        du=dx[:,:,2*len(b):3*len(b)]+mat.reshape(B,6,3).transpose(0,2,1)@dx[:,:,:2*len(b)].reshape(B,6,-1)
        du=(du*(u>0)).reshape(B*3,-1)
        return [z.reshape(B*3,-1).T@du,du.sum(0),x.T@dh,dh.sum(0),h.T@d,d.sum(0)]
    return base+(h@H+e).reshape(B,3,-1),backward

def rel_train(train,mode,seed,epochs,bs):
    p=init([train['z'].shape[-1],64],seed)+init([194,128,train['v'].shape[-1]],seed+1,True)
    opt=Adam(p); rng=np.random.default_rng(seed); perm=np.random.default_rng(seed+5)
    for ep in range(epochs):
        order=rng.permutation(len(train['y'])); losses=[]
        for s in batches(len(order),bs):
            rows=order[s]; y=train['y'][rows]; n=train['n'][rows]
            i,t,w=flat_pos(n)
            pred,grad=relation(p,train['z'][rows].astype('f'),train['v'][rows].astype('f'),mode,perm.random(len(y))<.5)
            prob=soft(pred[i,t]); j=np.arange(len(i))
            losses.append(float(-w@np.log(prob[j,y[i]].clip(1e-30))))
            prob[j,y[i]]-=1
            d=np.zeros_like(pred); d[i,t]=prob*w[:,None]
            opt.step(grad(d))
        print(mode,ep+1,round(float(np.mean(losses)),5),flush=True)
    return p

def pair(a,b,y,seed):
    # Stratified paired bootstrap via a three-outcome multinomial per class.
    delta=(a==y).astype(int)-(b==y).astype(int)
    rng=np.random.default_rng(seed); dist=np.zeros(3000)
    for c in np.unique(y):
        vals=delta[y==c]; ns=np.bincount(vals+1,minlength=3)
        m=rng.multinomial(len(vals),ns/len(vals),len(dist))
        dist+=m[:,2]-m[:,0]
    return dict(wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                delta_pp=float(delta.mean()*100),ci95_pp=np.percentile(dist*100/len(y),[2.5,97.5]).tolist())

def evaluate(d,rows,preds,out,seed):
    y=d['y'][rows]; n=d['n'][rows]; ans={}; j=np.arange(len(rows))
    for k in (1,2,3):
        t=np.minimum(k,n)-1
        at={name:a[j,t] for name,a in preds.items()}
        stats={'N':len(y),'mean_strokes':float((t+1).mean()),
               'accuracy_pct':{name:float(100*(v==y).mean()) for name,v in at.items()}}
        for p,q in [('R3','R2'),('R3','R1'),('R3','R4'),('R3','R0')]:
            if p in at:
                stats[p+'-'+q]=pair(at[p],at[q],y,seed)
                if k==3 and (n>=3).any():
                    m=n>=3
                    stats[p+"-"+q+"_at_least_3"]=dict(N=int(m.sum()),**pair(at[p][m],at[q][m],y[m],seed))
        ans[str(k)]=stats
    np.savez_compressed(out/'predictions_private.npz',ids=d['ids'][rows],y=y,n=np.minimum(n,3),
                        **{k:np.where(np.arange(3)<n[:,None],v,-1).astype('i2') for k,v in preds.items()})
    return ans

def run(train,val,groups,out,mode,seed,epochs,bs,tag):
    out.mkdir(parents=True,exist_ok=False)
    rows=groups['eval']; preds={}; results={'cache':tag,'seed':seed,'epochs':epochs,'batch':bs}
    rng=np.random.default_rng(seed+93); flags=rng.random(len(rows))<.5
    if mode=='relation':
        for m in ('R0','R1','R2','R3','R4'):
            if m!='R0':
                p=rel_train(train,m,seed,epochs,bs); np.savez(out/(m+'.npz'),*p)
                with np.load(out/(m+'.npz')) as f: p=[f[k] for k in f.files]
            pred=[]
            for s in batches(len(rows),bs):
                r=rows[s]; base=val['v'][r].astype('f')
                if m=='R0': h=base
                else:
                    z=val['z'][r].astype('f')
                    h=relation(p,z,base,m,flags[s])[0]
                    if s.start==0:
                        for k in (1,2):
                            x=z.copy(); x[:,k:]=99; b=base.copy(); b[:,k:]=99
                            check(np.array_equal(h[:,:k],relation(p,x,b,m,flags[s])[0][:,:k]),'R future leak')
                pred.append(h.argmax(-1))
            preds[m]=np.concatenate(pred)
        results['relation_suffix99_max_diff']=0.

    results['budget']=evaluate(val,rows,preds,out,seed)
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(tag,results['budget']['3']['accuracy_pct'])
    return results

class Three:
    'Gather only real prefixes up to three from a flat all-prefix array.'
    def __init__(self,data,n):
        self.data=data
        self.n=n
        self.start=n.cumsum()-n
        self.shape=(len(n),3,data.shape[-1])
    def __getitem__(self,rows):
        k=np.arange(3)
        n=self.n[rows,None]
        a=self.data[self.start[rows,None]+np.minimum(k,n-1)]
        return np.where((k<n)[...,None],a,0)

def load_data(path,split,keys):
    meta=json.loads((path/'manifest.json').read_text())
    check(meta.get('split')==split and meta.get('track')=='A' and meta.get('complete') is True,'bad cache provenance')
    with np.load(path/'index.npz',allow_pickle=False) as f:
        d={k:f[k] for k in ('ids','n','y')}
    size=483000 if split=='train' else 103500
    check(all(x.shape==(size,) for x in d.values()),'need official full split')
    check(len(np.unique(d['ids']))==size and d['n'].min()>=1 and d['n'].dtype.kind in 'iu','bad ids/n')
    check(np.array_equal(np.bincount(d['y']),np.full(345,size//345)),'wrong class counts')
    flat=meta.get('layout')=='flat-all'
    check(flat or meta.get('layout','dense3')=='dense3','unknown layout')
    if keys=='all': check(flat,'SPN requires all real prefixes, not a k=3 cache')
    for key in 'zv':
        a=np.load(path/(key+'.npy'),mmap_mode='r')
        shape=(int(d['n'].sum()),) if flat else (size,3)
        check(a.shape==shape+(512 if key=='z' else 345,),'bad prefix cache, Top-5 not supported')
        check(all(np.isfinite(a[s]).all() for s in batches(len(a),2048)),'non-finite inputs')
        d[key]=Three(a,d['n']) if flat and keys!='all' else a
    return d,meta

def roles(val,path,mode):
    ids={str(v):i for i,v in enumerate(val['ids'].astype(str))}
    groups={k:[] for k in ('fit','cal','eval')}; seen=set(); clusters={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key=row['id']; role=row['role']; group=row['group'].strip()
            check(key in ids and key not in seen and role in groups and group,'invalid manifest row')
            check(clusters.setdefault(group,role)==role,'trajectory overlaps across roles')
            groups[role].append(ids[key]); seen.add(key)
    check(groups['eval'] and (mode=='relation' or (groups['fit'] and groups['cal'])),'need separate roles')
    return {k:np.asarray(v,dtype=int) for k,v in groups.items()}


def demo(out):
    from study.temporal51_bonus4_spn import run_spn
    rng=np.random.default_rng(2401)
    def fake(N,off):
        y=rng.integers(0,2,N); n=rng.integers(1,4,N); n[rng.random(N)<.75]=3
        z=np.zeros((N,3,512),'f')
        z[:,0,:16]=2*y[:,None]-1; z[:,1,:16]=-z[:,0,:16]
        v=np.full((N,3,345),-12.,'f'); v[:,:,:2]=0
        return dict(z=z,v=v,y=y,n=n,ids=np.arange(N)+off)
    gs={'fit':np.arange(768),'cal':np.arange(768,960),'eval':np.arange(960,1344)}
    a=run(fake(1024,0),fake(1344,10000),gs,out/'trn','relation',17,5,128,'SYNTHETIC_ORDER')
    check(a['budget']['3']['R3-R2_at_least_3']['delta_pp']>20,'order control')
    def events(N,off):
        y=rng.integers(0,3,N); n=rng.integers(1,9,N)
        owner=np.repeat(np.arange(N),n)
        step=np.arange(len(owner))-(n.cumsum()-n)[owner]
        ready=step>=rng.integers(0,5,N)[owner]
        z=rng.normal(size=(len(owner),8)).astype('f')*.15
        z[:,0]=2*ready-1
        v=np.zeros((len(owner),3),'f')
        cls=(y[owner]+(~ready)*rng.integers(1,3,len(owner)))%3
        v[np.arange(len(cls)),cls]=rng.uniform(2.,3.,len(cls))
        return dict(z=z,v=v,y=y,n=n,ids=np.arange(N)+off)
    from study.temporal51_bonus4_spn import actor, replay
    val=events(1344,10000)
    run_spn(events(768,0),val,gs,out/'spn',17,4,128,'SYNTHETIC_EVENT',16,.06,12)
    def restore(f):
        with np.load(out/'spn'/f) as data: return [data[k] for k in data.files]
    r=replay(val,gs['eval'],restore('classifier.npz'),128)
    pr=actor(restore('actor.npz'),r['x'])[0]
    correct=r['pred']==np.repeat(r['y'],r['n'])
    check(pr[correct].mean()>pr[~correct].mean(),'SPN did not detect the synthetic signal')
    print('PASS SYNTHETIC ONLY. No course scores.')

def main():
    from study.temporal51_bonus4_spn import run_spn
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['demo','relation','spn','both'])
    for key in ['train','val','roles','out']:
        ap.add_argument('--'+key,type=Path,required=key=='out')
    ap.add_argument('--seed',type=int,default=5511)
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--policy-epochs',type=int,default=16)
    ap.add_argument('--cost',type=float,default=.06)
    args=ap.parse_args()
    if args.mode=='demo': return demo(args.out)
    check(args.train and args.val and args.roles and min(args.batch,args.epochs,args.policy_epochs)>0
          and 0<=args.cost<np.inf,'missing inputs or invalid budget')
    scope='all' if args.mode!='relation' else 'trn'
    train,m0=load_data(args.train,'train',scope)
    val,m=load_data(args.val,'val',scope)
    check(m['vision_sha256']==m0['vision_sha256'] and m['adapter']==m0['adapter'],'backbone mismatch')
    check(not np.intersect1d(train['ids'].astype(str),val['ids'].astype(str)).size,'train/val overlap')
    groups=roles(val,args.roles,args.mode)
    m=dict(val=m,train=m0,roles_sha256=hashlib.sha256(args.roles.read_bytes()).hexdigest(),
           counts={k:len(v) for k,v in groups.items()})
    def dense(d):
        return dict(d,**{k:Three(d[k],d['n']) for k in ('z','v')}) if scope=='all' else d
    if args.mode in ['relation','both']:
        run(dense(train),dense(val),groups,args.out/'trn','relation',args.seed,args.epochs,args.batch,m)
    if args.mode in ['spn','both']:
        run_spn(train,val,groups,args.out/'spn',args.seed,args.epochs,args.batch,m,args.policy_epochs,args.cost)

if __name__=='__main__': main()
