"""Read only saved validation predictions and the frozen ranking model, on CPU."""
from study.memory38 import dat
from study.wait29 import subset
from pathlib import Path
import torch,numpy as np
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    raw,top,p=dat('cal');ids,n,y,c,w=raw
    assert len(n)==24150 and (np.bincount(y)==70).all()
    out=dict(ids=ids,n=n,y=y)
    steps=np.arange(n.sum())-np.repeat(n.cumsum()-n,n)+1
    assert (steps>=1).all()
    def store(k,a,b):
        assert len(a)==n.sum() and a.shape==b.shape
        out[k+'_pred']=a.astype('int16');out[k+'_p']=b.astype('f')
    win=[];prob=[]
    for i in range(0,len(top),2048):
        sl=slice(i,i+2048);r=np.arange(len(top[sl]))
        b=np.zeros((len(r),345),'f');b[r[:,None],top[sl]]=p[sl]
        v=np.zeros((len(r),3,345),'f')
        v[r[:,None,None],np.arange(3)[None,:,None],c[sl,:3]]=w[sl,:3]
        b+=.5*v.mean(1)
        mx=b.max(1);win.append(np.where(mx==b[r,top[sl,0]],top[sl,0],b.argmax(1)))
        prob.append(mx/1.5)
    store('committee25',np.concatenate(win),np.concatenate(prob))
    with np.load('runs/vote48/cal.npz') as z:
        for k in ('ids','n','y'):assert np.array_equal(z[k],out[k])
        assert np.array_equal(z['old'],out['committee25_pred'])
        store('committee39',z['base39'][:,0],z['base39_p'][:,0])
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    def extra(src):
        with np.load(src+'/val.npz') as z:
            val=subset(tuple(z[k] for k in ('ids','n','y','top','prob')),order[:,230:].ravel())
        assert all(np.array_equal(a,b) for a,b in zip(val[:3],raw[:3]))
        return val[3:]
    for i,key in enumerate(['geometry','resnet18','vit','densenet','gru','convnext']):
        store(key,c[:,i,0],w[:,i,0])
    a,b=extra('long50/runs/transformer')
    store('transformer',a[:,0],b[:,0])
    for name,src in [('iid','runs/cons32/focus'),('grouped','runs/path45/grouped')]:
        a,b=extra(src);store('point_'+name,a[:,0],b[:,0])
        win=[];prob=[]
        for i in range(0,len(a),2048):
            sl=slice(i,i+2048);r=np.arange(len(a[sl]))[:,None]
            v=np.zeros((len(r),345),'f');v[r,a[sl]]=75*b[sl];v[r,c[sl,1]]+=25*w[sl,1]
            win.append(v.argmax(1));prob.append(v.max(1)/100)
        store('pair_'+name,np.concatenate(win),np.concatenate(prob))
    d=Path('runs/confidence_cal');d.mkdir(exist_ok=True)
    np.savez_compressed(d/'validation.npz',**out);print(len(n),n.sum(),len(out))
if __name__=='__main__':main()
