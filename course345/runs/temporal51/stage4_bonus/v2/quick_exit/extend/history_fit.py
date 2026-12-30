"""OOF class history for Task 4. Only estimates from other fit sketches are features."""
from fit_shape import *
H=E/'history'
def context(logits,pred,t):
    # Prefix distribution. Top-1 is taken from the unchanged classifier.
    rep=[];sec=[]
    for sl in tr.batches(len(pred),2048):
        p=tr.soft(logits[sl])
        vals=np.sort(np.partition(p,-5,axis=1)[:,-5:],axis=1)[:,::-1]
        entropy=-np.sum(p*np.log(np.maximum(p,1e-18)),axis=1)
        p[np.arange(len(p)),pred[sl]]=0.
        sec.append(p.argmax(1))
        rep.append(np.column_stack([entropy,vals[:,1:4],vals.sum(1),np.sum(p*p,1),np.log(np.maximum(vals[:,1],1e-9))]))
    order=np.column_stack([pred,np.concatenate(sec)])
    return np.concatenate(rep).astype('f'),order
def meta_for(r,d,rows,clf):
    glob=d['n'].cumsum()-d['n']
    delta=np.repeat(glob[rows]-r['start'],r['n'])
    z=np.empty((len(delta),345),'f')
    for sl in tr.batches(len(delta),2048):
        z[sl]=d['v'][np.arange(sl.start,sl.stop)[0:len(delta[sl])]+delta[sl]].astype('f')+r['x'][sl,:64]@clf[2]+clf[3]
    return context(z,r['pred'],r['t'])
def groupfold(r):
    with (D/'roles.csv').open(encoding='utf-8-sig') as f:
        g={int(row['id']):int(row['group'][:12],16)%5 for row in csv.DictReader(f) if row['role']=='fit'}
    return np.repeat([g[int(i)] for i in r['ids']],r['n'])
def key(r,order):
    t=np.minimum(5,r['t'])-1
    band=np.minimum(7,(r['confidence']*8).astype('i8'))
    return t*8+band,order+345*t[:,None]
def table(r,order,mask):
    # Only one-step event outcomes in the lookup. No budget fitting by drawing.
    at=np.arange(len(mask));live=np.ones(len(mask),bool);live[r['end']]=False
    y=np.repeat(r['y'],r['n'])
    hit=(r['pred']==y).astype('f')
    nextidx=np.minimum(at+1,np.repeat(r['end'],r['n']))
    label=np.column_stack([hit,hit[nextidx]-hit,~live,r['pred'][nextidx]!=r['pred'],
                    r['confidence'][nextidx]-r['confidence']]).astype('d')
    bins,idx=key(r,order)
    n=np.bincount(bins[mask],minlength=40)
    avg=np.stack([np.bincount(bins[mask],weights=x[mask],minlength=40) for x in label.T],1)/(1+n[:,None])
    resid=label-avg[bins]
    tables=[]
    for k in [0,1]:
        ix=idx[mask,k]
        count=np.bincount(ix,minlength=345*5)
        sums=np.stack([np.bincount(ix,weights=x[mask],minlength=345*5) for x in resid.T],1)
        tables.append(np.column_stack([sums/(count[:,None]+25),np.log1p(count)]))
    return np.stack(tables).astype('f')
def lookup(r,order,tab):
    _,idx=key(r,order)
    return np.column_stack([tab[0,idx[:,0]],tab[1,idx[:,1]]])
def hist_features(r,g,ctx,hist):
    s=features(r,g)['Shape']
    return dict(Posterior=np.column_stack([s,ctx]),History=np.column_stack([s,ctx,hist]))
def restore_hist(seed):
    ans={};pack=torch.load(H/f'hist{seed}.pt',map_location='cpu',weights_only=True)
    for key,(mu,sd,state) in pack.items():
        m=model(len(mu),8);m.load_state_dict(state)
        ans[key]=(mu,sd,m.eval())
    return ans,np.load(H/f'table{seed}.npy')
@torch.no_grad()
def history_scores(r,g,ctx,order,bundle):
    models,tab=bundle
    x=hist_features(r,g,ctx,lookup(r,order,tab))
    outputs={}
    for key,(mu,sd,m) in models.items():
        z=m(((torch.tensor(x[key])-mu)/sd).clamp(-6,6))
        raw=(-z[:,::2]/(1+nn.functional.softplus(z[:,1::2]))).double().numpy()
        outputs[key]=raw
        outputs[key+'Mori']=raw+.25*r['mori'][:,None]
    return outputs
def check_hist(a,d,gs,bundle,clf):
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
        logits=v.reshape(-1,345)+r['x'][:,:64]@clf[2]+clf[3]
        ctx,order=context(logits,r['pred'],r['t'])
        return np.column_stack([geo,*history_scores(r,geo,ctx,order,bundle).values()]).reshape(len(ii),8,-1)
    old=run(z,v,vdraw)
    for k in [1,2,3,5,7]:
        c=z.copy();b=v.copy();c[:,k:]=99;b[:,k:]=99
        draws=[sk[:k]+[np.full_like(s,99) for s in sk[k:]] for sk in vdraw]
        np.testing.assert_array_equal(old[:,:k],run(c,b,draws)[:,:k])
    c=z.copy();b=v.copy();c[:-1]=99;b[:-1]=99
    np.testing.assert_array_equal(old[-1],run(c,b,vdraw[::-1][:-1]+vdraw[-1:])[-1])
    return dict(suffix99=0.,reset=True,drawings=len(ii))
def main():
    tic=time.perf_counter();d,gs=data();a=prepare.verify()
    fit=make_geom(a,0);cal=make_geom(a,2)
    for seed in SEEDS:
        clf,old=frozen(seed)
        r=make(d,gs,'fit',clf,fit)
        ctx,order=meta_for(r,d,gs['fit'],clf)
        folds=groupfold(r)
        h=np.empty((len(order),12),'f')
        for j in range(5):
            mask=folds!=j
            tab=table(r,order,mask);h[~mask]=lookup(r,order,tab)[~mask]
        assert np.isfinite(h).all()
        np.save(H/f'table{seed}.npy',table(r,order,np.ones(len(order),bool)))
        feat=hist_features(r,fit[1],ctx,h)
        y,live=targets(r)
        heads={k:train_head(x[live],y[live,2:],seed) for k,x in feat.items()}
        torch.save(heads,H/f'hist{seed}.pt')
        del feat,r
        bundle=restore_hist(seed)
        checks=check_hist(a,d,gs,bundle,clf)
        r=make(d,gs,'cal',clf,cal);ctx,order=meta_for(r,d,gs['cal'],clf)
        q=thresholds(r,history_scores(r,cal[1],ctx,order,bundle),None)
        dumpx('history/freeze'+str(seed)+'.json',dict(seed=seed,thresholds=q,code=sha(Path(__file__)),
            model=sha(H/f'hist{seed}.pt'),table=sha(H/f'table{seed}.npy'),checks=checks,fold_prefix_counts=np.bincount(folds).tolist()))
        print(seed,checks,'seconds',round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':main()
