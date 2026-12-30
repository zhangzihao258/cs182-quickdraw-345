"""Stroke-event SPN adaptation: frozen prefix CNN -> causal LSTM, classifier,
Bernoulli stop policy trained with REINFORCE. No network fusion or test loader.
"""
from pathlib import Path
import json
import numpy as np
from study.temporal51_bonus4 import Adam, check, init, soft, pair, batches

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50,50)))

def recurrent(p,z,v):
    """A batch of equal-length trajectories. Length is not a network feature."""
    W,b,H,e=p
    B,L,D=z.shape; h=np.zeros((B,len(H)),dtype=z.dtype); c=np.zeros_like(h)
    memo=[]; hs=[]
    for t in range(L):
        x=np.concatenate([z[:,t],h],1)
        a=x@W+b
        i,f,o=np.split(sigmoid(a[:,:3*len(H)]),3,axis=1)
        g=np.tanh(a[:,3*len(H):])
        memo.append((x,i,f,o,g,c))
        c=f*c+i*g
        h=o*np.tanh(c)
        hs.append(h)
    states=np.stack(hs,1)
    # Residual classification over the frozen CNN logits, no future frame.
    scores=v+states@H+e
    def backward(d):
        dW=np.zeros_like(W); db=np.zeros_like(b)
        dh=np.zeros_like(h); dc=np.zeros_like(c)
        for t in reversed(range(L)):
            x,i,f,o,g,prev=memo[t]
            tc=np.tanh(f*prev+i*g)
            dh=dh+d[:,t]@H.T
            dc=dc+dh*o*(1-tc*tc)
            da=np.concatenate([dc*g*i*(1-i),dc*prev*f*(1-f),
                               dh*tc*o*(1-o),dc*i*(1-g*g)],1)
            dW+=x.T@da; db+=da.sum(0)
            dh=da@W[D:].T; dc=dc*f
        return [dW,db,states.reshape(-1,len(H)).T@d.reshape(-1,len(e)),d.sum((0,1))]
    return scores,states,backward

def packed(d,rows,bs,rng=None):
    # Buckets only for offline batching. No future padding enters any hidden state.
    n=d['n']; starts=n.cumsum()-n; sizes=n[rows]; jobs=[]
    order=np.argsort(sizes,kind='stable')
    vals,first,counts=np.unique(sizes[order],return_index=True,return_counts=True)
    for l,j,c in zip(vals,first,counts):
        r=rows[order[j:j+c]].copy()
        if rng is not None: rng.shuffle(r)
        for sl in batches(len(r),max(1,min(bs,4096//int(l)))):
            jobs.append((r[sl],l))
    if rng is not None: rng.shuffle(jobs)
    for r,l in jobs:
        yield r,starts[r,None]+np.arange(l)

def learn_lstm(d,seed,bs,epochs,width):
    dim=d['z'].shape[-1]; k=d['v'].shape[-1]
    p=init([dim+width,width*4],seed)+init([width,k],seed+1,True)
    p[1][width:2*width]=1
    opt=Adam(p); rng=np.random.default_rng(seed)
    for ep in range(epochs):
        total=0.
        for rows,j in packed(d,np.arange(len(d['n'])),bs,rng):
            out,_,back=recurrent(p,d['z'][j].astype('f'),d['v'][j].astype('f'))
            pr=soft(out).reshape(-1,k)
            labels=np.repeat(d['y'][rows],j.shape[1]); ix=np.arange(len(labels))
            total-=float(np.log(pr[ix,labels].clip(1e-30)).sum())/j.shape[1]
            pr[ix,labels]-=1
            g=back(pr.reshape(out.shape)/len(ix))
            norm=np.sqrt(sum(float((x*x).sum()) for x in g))
            check(np.isfinite(norm),'nonfinite LSTM gradient')
            opt.step([x*min(1.,5./max(norm,1e-8)) for x in g])
        print('SPN classifier',ep+1,total/len(d['n']),flush=True)
    return p

def observe(p,z,v):
    out,h,_=recurrent(p,z,v)
    prob=soft(out)
    top=np.partition(prob,-2,axis=-1)[:,:,-2:]
    a=top[:,:,1]
    x=np.concatenate((h,a[:,:,None],(a-top[:,:,0])[:,:,None]),axis=2)
    return x,prob.argmax(-1)

def replay(d,rows,p,bs):
    n=d['n'][rows]; start=n.cumsum()-n
    x=np.empty((int(n.sum()),len(p[2])+2),'f'); label=np.empty(len(x),int)
    pos=np.full(len(d['n']),-1); pos[rows]=np.arange(len(rows))
    for r,j in packed(d,rows,bs):
        loc=start[pos[r],None]+np.arange(j.shape[1])
        x[loc],label[loc]=observe(p,d['z'][j].astype('f'),d['v'][j].astype('f'))
    return dict(x=x,pred=label,n=n,start=start,end=start+n-1,y=d['y'][rows],ids=d['ids'][rows])

def actor(p,x):
    w,b,u,c=p
    h=np.tanh(x@w+b)
    prob=sigmoid(h@u+c)[...,0]
    def logit_grad(d):
        dh=(d[:,None]@u.T)*(1-h*h)
        return [x.T@dh,dh.sum(0),h.T@d[:,None],np.array([d.sum()],dtype=x.dtype)]
    return prob,logit_grad

def first(score,threshold,start,end):
    hits=score>=threshold
    # Only the external environment falls back to the last prediction at EOF.
    return np.minimum(np.minimum.reduceat(np.where(hits,np.arange(len(score)),len(score)),start),end)

def train_policy(r,seed,bs,epochs,cost):
    """One Bernoulli rollout per drawing/update. Terminal fallback has no policy gradient."""
    p=init([r['x'].shape[1],32,1],seed,True); p[-1][:]=-1.
    opt=Adam(p,.003); rng=np.random.default_rng(seed); baseline=0.
    for _ in range(epochs):
        order=rng.permutation(len(r['n']))
        for sl in batches(len(order),bs):
            rr=order[sl]; n=r['n'][rr]; end=n.cumsum()-1; start=end-n+1
            idx=np.arange(n.sum()); owner=np.repeat(np.arange(len(rr)),n)
            j=idx-start[owner]+r['start'][rr][owner]
            pr,back=actor(p,r['x'][j])
            draw=(rng.random(len(idx))<pr)
            s=first(draw,.5,start,end)
            correct=r['pred'][j[s]]==r['y'][rr]
            reward=2.*correct-1.-cost*(s-start)
            used=(idx<=s[owner]) & (idx<end[owner])
            deriv=(pr-draw.astype('f'))*(reward-baseline)[owner]*used/len(rr)
            if used.any(): opt.step(back(deriv.astype('f')))
            baseline=.95*baseline+.05*float(reward.mean())
    return p

def choose(r,score,target):
    low=-1e-6; high=1.000001
    def search(q): return (first(score,q,r['start'],r['end'])-r['start']+1).mean()
    for _ in range(30):
        mid=(low+high)/2
        if search(mid)<target: low=mid
        else: high=mid
    return min((low,high),key=lambda q:abs(search(q)-target))

def evaluate(cal,ev,p,out,seed):
    ans={}; dump={'ids':ev['ids'],'y':ev['y']}
    ca={'conf':cal['x'][:,-2],'spn':actor(p,cal['x'])[0]}
    ee={'conf':ev['x'][:,-2],'spn':actor(p,ev['x'])[0]}
    def stats(key,s,score=None,th=None):
        t=s-ev['start']+1; early=t<ev['n']; pred=ev['pred'][s]; hit=pred==ev['y']
        a=dict(mean=float(t.mean()),acc_pct=float(100*hit.mean()),early_pct=float(100*early.mean()),
               early_correct_pct=float(100*(early&hit).mean()),early_wrong_pct=float(100*(early&~hit).mean()))
        dump[key+'_class']=pred; dump[key+'_step']=t
        if score is not None:
            fire=score[s]>=th
            a.update(threshold=float(th),fire_pct=float(100*fire.mean()),fallback_pct=float(100*(~fire).mean()),
                     fire_acc_pct=float(100*hit[fire].mean()) if fire.any() else None)
        return a
    for k in (2,3,5,'tau80'):
        name=str(k)
        if k=='tau80':
            target=float((first(ca['conf'],.8,cal['start'],cal['end'])-cal['start']+1).mean())
        else:
            target=float(np.minimum(k,cal['n']).mean())
        res={'target_cal_mean':target,'N':len(ev['n'])}
        if k!='tau80':
            res['fixed']=stats(name+'_fixed',np.minimum(ev['start']+k-1,ev['end']))
        for m in ca:
            q=.8 if k=='tau80' and m=='conf' else choose(cal,ca[m],target)
            s=first(ee[m],q,ev['start'],ev['end'])
            res[m]=stats(name+'_'+m,s,ee[m],q)
            res[m]['cal_mean']=float((first(ca[m],q,cal['start'],cal['end'])-cal['start']+1).mean())
        gap=res['spn']['mean']-res['conf']['mean']
        res['mean_gap']=gap
        res['matched_0.01']=bool(abs(gap)<=.01 and all(abs(res[m]['cal_mean']-target)<=.01 for m in ca))
        res['spn_minus_conf']=pair(dump[name+'_spn_class'],dump[name+'_conf_class'],ev['y'],seed)
        ans[name]=res
    np.savez_compressed(out/'spn_private.npz',**dump)
    return ans

def run_spn(train,val,groups,out,seed,epochs,bs,tag,policy_epochs=16,cost=.06,width=64):
    out.mkdir(parents=True,exist_ok=False)
    p=learn_lstm(train,seed,bs,epochs,width)
    np.savez(out/'classifier.npz',*p)
    with np.load(out/'classifier.npz') as f: p=[f[k] for k in f.files]
    fit=replay(val,groups['fit'],p,bs)
    check(np.any(fit['n']>1),'no trainable transitions')
    a=train_policy(fit,seed+100,bs,policy_epochs,cost)
    np.savez(out/'actor.npz',*a)
    with np.load(out/'actor.npz') as f: a=[f[k] for k in f.files]
    cal=replay(val,groups['cal'],p,bs)
    ev=replay(val,groups['eval'],p,bs)
    # Reloaded policy and classifier. Compare fixed-layout prefix before/after mutation.
    count=0
    for r,j in packed(val,groups['eval'],bs):
        if j.shape[1]<2: continue
        z=val['z'][j].astype('f'); v=val['v'][j].astype('f')
        cut=j.shape[1]//2
        old,label=observe(p,z,v); prob=actor(a,old)[0]
        z[:,cut:]=99; v[:,cut:]=99
        new,changed=observe(p,z,v)
        for before,after in [(old,new),(prob,actor(a,new)[0]),(label,changed)]:
            check(np.array_equal(before[:,:cut],after[:,:cut]),'SPN future leak')
        count+=len(r)
        if count>=512: break
    check(count,'no multi-stroke evaluation cases')
    data=dict(seed=seed,cost=cost,epochs=epochs,policy_epochs=policy_epochs,batch=bs,width=width,cache=tag,
              suffix99_max_diff=0.,suffix_checked=int(count),budget=evaluate(cal,ev,a,out,seed))
    (out/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print('SPN k=3',data['budget']['3'],flush=True)
    return data
