"""Offline numerical and split tests. No user files or network."""
import tempfile
from pathlib import Path
import numpy as np
from study import temporal51_bonus4 as m, temporal51_bonus4_spn as sp

rng=np.random.default_rng(42)

def gradient(p,fn,grad):
    eps=1e-6
    for w,g in zip(p,grad):
        d=rng.normal(size=w.shape)
        w+=eps*d
        hi=fn()
        w-=2*eps*d
        lo=fn()
        w+=eps*d
        np.testing.assert_allclose((hi-lo)/(2*eps),(g*d).sum(),atol=1e-6,rtol=1e-5)

def test():
    for mode in ('R1','R2','R3','R4'):
        z=rng.normal(size=(6,3,5)); offset=rng.normal(size=(6,3,7))
        flags=np.array([0,1,0,1,1,0],bool)
        p=[v.astype('d') for v in m.init([5,3],1)+m.init([11,6,7],2)]
        # Finite differences need a smooth point away from zero-bias ReLU kinks.
        p[3][:]=rng.normal(size=p[3].shape)
        q=rng.normal(size=offset.shape)
        fn=lambda: m.relation(p,z,offset,mode,flags)
        g=fn()[1](q)
        gradient(p,lambda:float((fn()[0]*q).sum()),g)
        for k in (1,2):
            orig=z.copy()
            baseline=fn()[0][:,:k].copy()
            z[:,k:]=99
            np.testing.assert_array_equal(baseline,fn()[0][:,:k])
            z[:]=orig
    p=[v.astype('d') for v in m.init([12,16,1],5)]
    x=rng.normal(size=(20,12)); q=rng.normal(size=20)
    prob,back=sp.actor(p,x)
    gradient(p,lambda:float(q@sp.actor(p,x)[0]),back(q*prob*(1-prob)))
    # Exact expected two-step negative reward gradient versus REINFORCE.
    stop_r,wait_r=1.,-1.06
    def obj():
        a=sp.actor(p,x)[0]
        return -float((a*stop_r+(1-a)*wait_r).mean())
    d=((prob-1)*stop_r*prob+prob*wait_r*(1-prob))/len(prob)
    gradient(p,obj,back(d))
    p=[u.astype('d') for u in m.init([7,12],4)+m.init([3,6],6)]
    z=rng.normal(size=(5,6,4)); v=rng.normal(size=(5,6,6)); q=rng.normal(size=v.shape)
    gradient(p,lambda:float((sp.recurrent(p,z,v)[0]*q).sum()),sp.recurrent(p,z,v)[2](q))
    base,label=sp.observe(p,z,v)
    for k in (1,2,4,5):
        x,y=sp.observe(p,z[:,:k],v[:,:k])
        np.testing.assert_array_equal(x,base[:,:k])
        np.testing.assert_array_equal(y,label[:,:k])
        za=z.copy();va=v.copy();za[:,k:]=99;va[:,k:]=99
        np.testing.assert_array_equal(sp.observe(p,za,va)[0][:,:k],x)
    start=np.array([0,1,4]); end=np.array([0,3,8])
    scores=np.array([.3,.2,.9,.4,.1,.2,.3,.4,.5])
    np.testing.assert_array_equal(sp.first(scores,.8,start,end),[0,2,8])
    np.testing.assert_array_equal(sp.first(scores,0,start,end),start)
    np.testing.assert_array_equal(sp.first(scores,2,start,end),end)
    n=np.array([1,3,5]); raw=np.arange(9)[:,None]
    a=m.Three(raw,n)[np.array([2,0,1])]
    np.testing.assert_array_equal(a[:,:,0],[[4,5,6],[0,0,0],[1,2,3]])
    # No adjacent sketch contaminates one- and two-stroke prefixes.
    one=m.Three(raw+1,n)[np.array([0])]
    np.testing.assert_array_equal(one[:,:,0],[[1,0,0]])
    i,t,w=m.flat_pos(np.array([1,2,3,9]))
    np.testing.assert_allclose(np.bincount(i,weights=w),np.full(4,.25))
    assert list(np.bincount(t))==[4,3,2]
    with tempfile.TemporaryDirectory() as path:
        file=Path(path)/'roles.csv'
        val=dict(ids=np.arange(4))
        for bad in ['1,cal,A','0,cal,B','7,cal,Z']:
            file.write_text('id,role,group\n0,fit,A\n2,eval,C\n'+bad+'\n')
            try: m.roles(val,file,'spn')
            except ValueError: pass
            else: raise AssertionError('role validation missed an overlap')
        file.write_text('id,role,group\n0,fit,A\n1,cal,B\n2,eval,C\n')
        assert m.roles(val,file,'spn')['eval'][0]==2
    y=np.array([0,0,1,1])
    r=m.pair(y,1-y,y,42)
    assert r['delta_pp']==100 and r['ci95_pp']==[100,100]
    print('PASS directional gradients R1-R4 + LSTM + Bernoulli REINFORCE, cache, EOF, prefix invariance, balanced loss, roles and paired CI')
if __name__=='__main__': test()
