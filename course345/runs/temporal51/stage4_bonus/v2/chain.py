"""Real-data integration check. No metrics, threshold selection or evaluation IDs."""
from prepare import *
from study import temporal51_bonus4 as tr, temporal51_bonus4_spn as sp
from time import perf_counter
def put(folder,name,p):
    with (folder/(name+'.npz')).open('xb') as f: np.savez(f,*p)
def load(folder,name):
    with np.load(folder/(name+'.npz')) as f: return [f[k] for k in f.files]
@torch.inference_mode()
def features(model,pixels):
    x=inp(np.stack(pixels))
    h=model[:-1](x)
    z=model[-1][:-1](h)
    y=model[-1][-1](z)
    assert torch.isfinite(y).all() and torch.isfinite(z).all()
    return z.numpy().astype('f2'),y.numpy().astype('f2')
def export(model,a,ix):
    draws=[drawing(a,i) for i in ix]
    pixels=[render(d,t) for d in draws for t in range(1,len(d)+1)]
    z,v=map(np.concatenate,zip(*(features(model,pixels[s]) for s in tr.batches(len(pixels),32))))
    print('real smoke only',len(ix),len(z),flush=True)
    return dict(ids=a['ids'][ix],n=a['n'][ix],y=a['y'][ix],z=z,v=v)
def test(model,a,rt,ps):
    clf=load(ps,'classifier'); act=load(ps,'actor')
    params={m:load(rt,m) for m in ['R1','R2','R3','R4']}
    ix=np.flatnonzero((a['role']==0)&(a['n']>=4))[::150][:12]
    original=[drawing(a,i) for i in ix]
    def check(draws,k):
        pix=[render(d,t) for d in draws for t in range(1,k+1)]
        z,v=[x.astype('f').reshape(len(draws),k,-1) for x in features(model,pix)]
        x,y=sp.observe(clf,z,v)
        result=[np.stack(pix),z,v,x,y,sp.actor(act,x)[0]]
        if k==3:
            for m,p in params.items():
                result.append(tr.relation(p,z,v,m,np.arange(len(z))%2==0)[0])
        return result
    for k in (1,2,3):
        ref=check(original,k)
        for changed in [[d[:k]+[255-s for s in d[k:]] for d in original],
                        [d[:k] for d in original],[d+[255-d[0]] for d in original]]:
            for x,y in zip(ref,check(changed,k)):
                np.testing.assert_array_equal(x,y)
        z,v=ref[1:3]
        for which in (0,1):
            altered=[z.copy(),v.copy()]
            altered[which][:-1]=99
            x,y=sp.observe(clf,*altered)
            np.testing.assert_array_equal(x[-1],ref[3][-1])
            np.testing.assert_array_equal(y[-1],ref[4][-1])
            np.testing.assert_array_equal(sp.actor(act,x)[0][-1],ref[5][-1])
        sp.observe(clf,99-z,99-v)
        np.testing.assert_array_equal(sp.observe(clf,z,v)[0],ref[3])
    return dict(fit_drawings=len(ix),cuts=[1,2,3],modifications=['replace','delete','extend'],
        max_abs_diff=0.0,state_reset=True,backbone=HASH,layout='fixed batch, visible strokes only')
def smoke():
    assert __debug__
    start=perf_counter()
    a=verify()
    torch.set_num_threads(4);cv2.setNumThreads(1)
    model=net()
    with np.load(B/'train.npz') as f:
        b={k:f[k] for k in f.files}
    assert digest(b''.join(b[k].tobytes() for k in ['key','label','n','sizes','xy']))==read(B/'manifest.json')['groups']['train']['packed_sha256']
    b.update(st=np.r_[0,b['n'].cumsum()],ptr=np.r_[0,b['sizes'].cumsum()],ids=b['key'],y=b['label'])
    trix=np.arange(345)*1400
    fitix=np.flatnonzero(a['role']==0)[::100]
    for pack,ix in [(a,fitix),(b,trix)]:
        assert np.array_equal(pack['y'][ix],np.arange(345))
    out=D/'real_smoke_only'
    out.mkdir()
    train=export(model,b,trix)
    fit=export(model,a,fitix)
    del b
    dense=dict(train,**{k:tr.Three(train[k],train['n']) for k in ('z','v')})
    tic=perf_counter()
    for mode in ['R1','R2','R3','R4']:
        put(out,mode,tr.rel_train(dense,mode,5511,1,256))
    put(out,'classifier',sp.learn_lstm(train,5511,256,1,64))
    replay=sp.replay(fit,np.arange(len(fitix)),load(out,'classifier'),256)
    put(out,'actor',sp.train_policy(replay,5611,256,1,.06))
    end=perf_counter()
    aa=test(model,a,out,out)
    result=dict(kind='integration only, no course scores',train=345,fit=345,cal=0,eval=0,
        prefixes=[len(train['z']),len(fit['z'])],epochs=1,policy_epochs=1,seed=5511,
        head_seconds=end-tic,total_seconds=perf_counter()-start,causality=aa)
    save('real_smoke_only/checks.json',result)
    print(result)
if __name__=='__main__': smoke()
