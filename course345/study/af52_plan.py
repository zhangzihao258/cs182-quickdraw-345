"""Pre-registered sampling for the 345-class curriculum comparison.
Run from the L40S long50 directory, using only the existing course cache."""
from pathlib import Path
import numpy as np, json,hashlib,os,time
ROOT=Path('../runs/af52')
DATA=Path('fastdata')
SEED=52
EPOCHS=16
BS=280
N=483000
ARMS=['B','A','C','F','D','E']
EXTRAS={'transformer':['B_no_number','B_no_heading','B_no_both','B_permute'],
        'resnet18':['B_ink','B_order','B_heading','B_both']}
JOBS=[(m,k) for k in ARMS for m in EXTRAS]+[(m,k) for m,extra in EXTRAS.items() for k in extra]
def read(f):return json.loads(f.read_text())
def write(x,f):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(f)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def plan():
    return dict(seed=SEED,epochs=EPOCHS,batch=BS,updates=EPOCHS*(N//BS),jobs=JOBS,
        budget='483000 visible presentations per equivalent epoch, scratch, final epoch only, no early selection. Equal CE per view.',
        sampler=dict(A='full', B='0.4 full, else uniform incl last',
        C='exact 50% strictly partial overall, singletons always full; matched C and F pairs',
        D='exact 80% strictly partial overall, singletons always full',
        E='six equally sized slots 1,2,3,4,5,full clipped to actual length',
        F='same multiset as C per 2 epochs; both views in one update, singleton repeated'),
        validation='3042 permutation within class, 150 history fitting, 80 diagnostics, last 70 for fixed stage-wise calibration. q=0.80 inclusive. No test adjustment.',
        primary='16 epochs, calibrated 0.8, top1, mean observed strokes, early and correct, coverage, fixed three, full. C vs F grouping; B anchor. History heads only change confidence.',
        code=sha(Path(__file__)))
def sizes(part):
    ids=[];n=[]
    for i in range(345):
        with np.load(DATA/part/f'{i:03}.npz') as z:
            ids.append(z['ids']);n.append(z['n'])
    return np.concatenate(ids),np.concatenate(n).astype(np.int64)
def paired(n,cycle):
    # Each multi-stroke image gets at least one strictly incomplete view.
    # Give an additional incomplete view to as many long drawings as singletons.
    rng=np.random.default_rng([SEED,101,cycle])
    single=n==1;eligible=np.flatnonzero(n>=3)
    k=int(single.sum());assert len(eligible)>=k and N%2==0
    twice=rng.choice(eligible,k,replace=False)
    t0=n.copy();t1=1+(rng.random(N)*np.maximum(n-1,1)).astype(int)
    v=1+(rng.random(k)*(n[twice]-2)).astype(int)
    t0[twice]=v+(v>=t1[twice])
    assert (t0[~single]!=t1[~single]).all()
    # Each C epoch also has exactly half strictly incomplete pictures.
    both=np.zeros(N,bool);both[twice]=True
    one=np.flatnonzero(~single&~both);swap=rng.choice(one,len(one)//2,replace=False)
    t0[swap],t1[swap]=t1[swap],t0[swap]
    return t0,t1
def schedule(n,arm,epoch):
    assert len(n)==N and N%BS==0
    arm=arm.split('_')[0];rng=np.random.default_rng([SEED,epoch])
    rows=rng.permutation(N)
    if arm=='A':return rows,n[rows]
    if arm=='B':
        last=n[rows];return rows,np.where(rng.random(N)<.4,last,1+(rng.random(N)*last).astype(int))
    if arm=='D':
        t=n.copy();idx=rng.choice(np.flatnonzero(n>1),4*N//5,replace=False)
        t[idx]=1+(rng.random(len(idx))*(n[idx]-1)).astype(int)
        return rows,t[rows]
    if arm=='E':
        slot=rng.permutation(N)%6+1
        return rows,np.where(slot==6,n[rows],np.minimum(n[rows],slot))
    cycle,part=divmod(epoch-1,2)
    pair=paired(n,cycle)
    if arm=='C':return rows,pair[part][rows]
    assert arm=='F'
    j=np.random.default_rng([SEED,102,cycle]).permutation(N).reshape(2,-1)[part]
    return np.repeat(j,2),np.column_stack([pair[0][j],pair[1][j]]).ravel()
def signature(r,t):return hashlib.sha256(r.tobytes()+t.tobytes()).hexdigest()
def prepare():
    f=ROOT/'plan.json';info=json.loads(json.dumps(plan()))
    if f.exists():assert read(f)==info
    else:write(info,f)
    ids,n=sizes('train')
    assert len(np.unique(np.concatenate([ids,sizes('val')[0],sizes('test')[0]])))==690000
    assert len(n)==N and np.sum(n>1)>=4*N//5
    checks={};hist={}
    for arm in ARMS:
        summaries=[]
        for ep in range(1,EPOCHS+1):
            r,t=schedule(n,arm,ep)
            assert len(r)==N and (t>=1).all() and (t<=n[r]).all()
            if arm=='F':
                assert (r[::2]==r[1::2]).all()
                assert np.all((t[::2]!=t[1::2])|(n[r[::2]]==1))
            else:assert np.all(np.bincount(r,minlength=N)==1)
            if arm in ('C','F'):
                if ep%2:views=[]
                views.append(r*256+t);assert n.max()<256
                if not ep%2:
                    code=np.sort(np.concatenate(views))
                    assert np.all(np.bincount(code//256,minlength=N)==2)
                    h=hashlib.sha256(code.tobytes()).hexdigest()
                    if arm=='C':checks[str(ep)]=h
                    else:assert h==checks[str(ep)]
            summaries.append(dict(sha=signature(r,t),partial=int((t<n[r]).sum()),first=int((t==1).sum()),mean=float(t.mean())))
        total=sum(a['partial'] for a in summaries)
        if arm in 'ACDF':assert total==int(dict(A=0,C=.5,D=.8,F=.5)[arm]*N*EPOCHS)
        print(arm,total/(N*EPOCHS),flush=True)
        hist[arm]=summaries
    write(dict(checks=checks,hist=hist,singletons=int((n==1).sum()),unique=690000,plan=sha(f)),ROOT/'prepared.json')
if __name__=='__main__':prepare()
