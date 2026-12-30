"""Estimate top-1 correctness from visible confidence and stroke index.
Fit and lock using only validation. No adjustment of the 80% threshold by model."""
from fixed_confidence import np,O,sha,read,savecsv,evaluate,load_predictions,names,DEFAULTS,Path,json
import sys,time
D=O/'confidence_cal'
METHODS=('raw','global','stroke')
Q=.8
def position(n):
    return np.arange(n.sum())-np.repeat(n.cumsum()-n,n)+1
def stage(t):
    return np.searchsorted([1,2,3,4,5,8],t)
def curve(x,y):
    # Up to 64 equal-count bins. Never split identical scores.
    x=np.asarray(x,float);y=np.asarray(y,float)
    cuts=np.unique(np.quantile(x,np.arange(1,64)/64))
    g=np.searchsorted(cuts,x)
    n=np.bincount(g);sx=np.bincount(g,weights=x);sy=np.bincount(g,weights=y)
    blocks=[]
    for i in np.flatnonzero(n):
        blocks.append([sx[i]/n[i],sx[i]/n[i],sy[i],float(n[i])])
        while len(blocks)>1 and blocks[-2][2]*blocks[-1][3]>blocks[-1][2]*blocks[-2][3]:
            a,b=blocks[-2:];blocks[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
    xp=[];yp=[]
    for a,b,s,w in blocks:
        xp.append(float(a));yp.append(float(s/w))
        if b>a:xp.append(float(b));yp.append(float(s/w))
    assert (np.diff(xp)>0).all() and (np.diff(yp)>=-1e-12).all()
    return dict(x=xp,y=yp,count=int(len(x)))
def fit(p,ok,g):
    return {'global':curve(p,ok),'stroke':[curve(p[g==i],ok[g==i]) for i in range(7)]}
def transform(p,g,m,method):
    if method=='raw':return p
    if method=='global':return np.interp(p,m['global']['x'],m['global']['y'])
    a=np.empty(len(p),float)
    for i,c in enumerate(m['stroke']):
        sel=g==i;a[sel]=np.interp(p[sel],c['x'],c['y'])
    return a
def calibration(p,ok):
    idx=np.minimum((p*15).astype(int),14)
    bias=np.bincount(idx,weights=p.astype(float)-ok,minlength=15)
    return float(abs(bias).sum()/len(p)),float(((p.astype(float)-ok)**2).mean())
def lock():
    begin=time.time();path=D/'validation.npz'
    assert not (D/'locked.json').exists()
    z=dict(np.load(path))
    ids,n,y=[z[k] for k in ['ids','n','y']]
    assert len(np.unique(ids))==len(n)==24150 and (np.bincount(y)==70).all()
    for k in ('roll43','vote48'):
        src=O/k/'cal.npz'
        h=read(src.parent/('results.json' if k=='roll43' else 'frozen.json'))
        assert sha(src)==(h['files']['cal.npz'] if k=='roll43' else h['digest'])
        with np.load(src) as ref:
            for field in ['ids','n','y']:assert np.array_equal(z[field],ref[field])
            if k=='roll43':assert np.array_equal(z['committee25_pred'],ref['new'])
            else:
                assert np.array_equal(z['committee39_pred'],ref['base39'][:,0])
                assert np.array_equal(z['committee39_p'],ref['base39_p'][:,0])
    g=stage(position(n));target=np.repeat(y,n);models={}
    for key in names:
        c,p=z[key+'_pred'],z[key+'_p']
        assert len(c)==len(p)==n.sum() and ((p>=0)&(p<=1)).all()
        models[key]=fit(p,c==target,g)
    plan=dict(primary=Q,thresholds=DEFAULTS,main_method='stroke',models=models,drawings=len(n),prefixes=len(g),
           validation_sha=sha(path),code=sha(Path(__file__)),loader=sha(Path(__file__).with_name('fixed_confidence.py')),
           seconds=time.time()-begin,comparison='transformer minus resnet18, densenet, convnext; average difference paired by drawing. No test-dependent model choice.')
    (D/'locked.json').write_text(json.dumps(plan,indent=1),encoding='utf8')
    print('Frozen',len(models),len(n),len(g),np.bincount(g),plan['seconds'])
def paired(a,b,factor):
    d=(a.astype(float)-b)*factor
    mean=d.mean();r=1.96*d.std(ddof=1)/len(d)**.5
    return float(mean),float(mean-r),float(mean+r)
def test():
    start=time.time();lockfile=D/'locked.json';plan=read(lockfile)
    assert plan['code']==sha(Path(__file__)) and plan['loader']==sha(Path(__file__).with_name('fixed_confidence.py'))
    assert plan['validation_sha']==sha(D/'validation.npz')
    with np.load(O/'mgroup32/test.npz') as z:ids,n,y=z['ids'],z['n'].astype('int64'),z['y']
    with np.load(D/'validation.npz') as z:assert not np.intersect1d(ids,z['ids']).size
    g=stage(position(n));target=np.repeat(y,n);manifest={}
    old=O/'fixed_confidence';a0=read(old/'manifest.json')
    assert a0['primary']==plan['primary']==Q and a0['trace_sha256']==sha(old/'primary_traces.npz')
    traces=dict(ids=ids,n=n,y=y);rows=[];diag=[];history=[];allout={};pair=[]
    with np.load(old/'primary_traces.npz') as before:
        assert all(np.array_equal(u,before[k]) for u,k in [(ids,'ids'),(n,'n'),(y,'y')])
        for key,label,raw in load_predictions(O,manifest):
            ok=label==target;model=plan['models'][key];full=ok[n.cumsum()-1]
            for method in METHODS:
                p=transform(raw,g,model,method)
                ce,bs=calibration(p,ok)
                for q in plan['thresholds']:
                    a,t,h,c,j=evaluate(n,y,label,p,q)
                    se,sb=calibration(p[j],h)
                    rows.append(dict(model=key,method=method,**a,prefix_ece=ce,prefix_brier=bs,stop_ece=se,stop_brier=sb))
                    assert a['full_accuracy']==full.mean()
                    if key in ('transformer','resnet18','convnext','densenet'):
                        allout[key,method,q]=(t,h,c,(t<n)&h,(t<n)&~h)
                    if q!=Q:continue
                    if method=='raw':
                        assert np.array_equal(t,before[key+'_stop']) and np.array_equal(c,before[key+'_cross'])
                        assert np.array_equal(label[j],before[key+'_label']) and np.array_equal(p[j],before[key+'_confidence'])
                    for k,v in [('stop',t.astype('int16')),('pred',label[j]),('prob',p[j]),('cross',c)]:
                        traces[key+'_'+method+'_'+k]=v
                    assert np.all(p[position(n)<np.repeat(t,n)]<q) and np.array_equal(p[j]>=q,c) and np.all(t[~c]==n[~c])
                    for i,step in enumerate(['1','2','3','4','5','6-8','9+']):
                        m=g==i;sub=g[j]==i
                        diag.append(dict(model=key,method=method,step=step,prefixes=int(m.sum()),correct=float(ok[m].mean()),avg_conf=float(p[m].mean()),
                            prefix_ece=calibration(p[m],ok[m])[0],stops=int(sub.sum()),stop_acc=float(h[sub].mean()) if sub.any() else None,
                            reached=int((c&sub).sum()),reached_acc=float(h[c&sub].mean()) if (c&sub).any() else None))
                    if method=='stroke':
                        t0=before[key+'_stop'];h0=before[key+'_label']==y
                        history.append(dict(model=key,earlier=int((t<t0).sum()),later=int((t>t0).sum()),same=int((t==t0).sum()),
                            corrected=int((h&~h0).sum()),spoiled=int((~h&h0).sum()),net_correct=int(h.sum())-int(h0.sum())))
                        print(key,round(a['mean_strokes'],4),round(a['accuracy'],5),round(ce,5),round(se,5),flush=True)
    assert manifest==a0['source_sha256'] and len(rows)==len(names)*len(METHODS)*len(DEFAULTS)
    for (key,method,q),v in allout.items():
        if key=='transformer':continue
        u=allout['transformer',method,q]
        d=dict(method=method,threshold=q,reference=key,faster=int((u[0]<v[0]).sum()),slower=int((u[0]>v[0]).sum()),
               transformer_only_correct=int((u[1]&~v[1]).sum()),reference_only_correct=int((v[1]&~u[1]).sum()))
        for i,k in enumerate(['strokes','accuracy_pp','cross_pp','early_correct_pp','early_error_pp']):
            for j,w in zip(['','_low','_high'],paired(u[i],v[i],1 if i==0 else 100)):d[k+j]=w
        pair.append(d)
    savecsv(D/'metrics.csv',rows);savecsv(D/'paired.csv',pair);savecsv(D/'by_stroke.csv',diag);savecsv(D/'changes.csv',history)
    np.savez_compressed(D/'stops80.npz',**traces)
    (D/'results.json').write_text(json.dumps(dict(locked=sha(lockfile),sources=manifest,seconds=time.time()-start,files={k:sha(D/k) for k in ['metrics.csv','paired.csv','by_stroke.csv','changes.csv','stops80.npz']}),indent=2),encoding='utf8')
if __name__=='__main__':
    if sys.argv[1:]==['--fit']:lock()
    elif sys.argv[1:]==['--test']:test()
    else:raise SystemExit('Use --fit on validation, then --test with locked parameters.')
