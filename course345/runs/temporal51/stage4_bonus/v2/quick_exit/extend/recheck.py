from history_fit import *
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
@torch.inference_mode()
def check(a):
    ii=np.flatnonzero((a['role']==0)&(a['n']>=6))[::57][:12]
    draws=[prepare.drawing(a,i) for i in ii]
    nets=[(frozen(seed)[0],restore(seed),restore_hist(seed)) for seed in SEEDS]
    cnn=prepare.net()
    def run(draw,k):
        g=geometry(np.concatenate([z for sk in draw for z in sk[:k]]),np.array([[len(s) for s in sk[:k]] for sk in draw])).reshape(-1,16)
        pixels=np.stack([prepare.render(sk,t) for sk in draw for t in range(1,k+1)])
        f=cnn[:-1](prepare.inp(pixels));z=cnn[-1][:-1](f);v=cnn[-1][-1](z)
        z,v=[x.half().float().numpy().reshape(len(ii),k,-1) for x in [z,v]]
        out=[g]
        for clf,net,bundle in nets:
            x,yp=sp.observe(clf,z,v)
            r=dict(x=x.reshape(-1,x.shape[-1]),pred=yp.ravel(),start=np.arange(len(ii))*k,n=np.full(len(ii),k))
            attach(r)
            logits=v.reshape(-1,345)+r['x'][:,:64]@clf[2]+clf[3]
            ctx,order=context(logits,r['pred'],r['t'])
            out.extend([r['pred'],*scores(r,g,net).values(),*history_scores(r,g,ctx,order,bundle).values()])
        return np.column_stack(out)
    for k in [1,2,3,5]:
        base=run(draws,k)
        for alt in [[sk[:k]+[255-t for t in sk[k:]] for sk in draws],[sk[:k] for sk in draws],[sk+[255-sk[0]] for sk in draws]]:
            np.testing.assert_array_equal(base,run(alt,k))
    print('verified prefix invariance',flush=True)
    return dict(fit_drawings=len(ii),cuts=[1,2,3,5],seeds=SEEDS,methods_per_seed=8,max_diff=0.)
def main():
    d,gs=data();a=prepare.verify()
    out=check(a);results=[];checked=0
    ix=gs['eval'];expected=make_geom(a,3)
    for seed in SEEDS:
        clf,_=frozen(seed)
        r=make(d,gs,'eval',clf,expected)
        # Check that concatenating drawings exactly reproduces drawing-local stroke descriptors.
        jj=np.flatnonzero(a['role']==3)
        for i in range(0,len(ix),57):
            sketch=prepare.drawing(a,jj[i])
            g=geometry(np.concatenate(sketch),np.array([[len(s) for s in sketch]]))[0]
            np.testing.assert_array_equal(g,expected[1][r['start'][i]:r['end'][i]+1])
        with np.load(H/f'private{seed}.npz') as dataset:
            for m in rows(H/'metrics.csv'):
                if int(m['seed'])!=seed:continue
                steps=dataset[m['budget']+'_'+m['method']].astype(int)
                count=r['n'];assert np.all((steps>=1)&(steps<=count))
                hit=r['pred'][r['start']+steps-1]==r['y']
                for k,v in dict(mean=steps.mean(),acc_pct=hit.mean()*100,early_wrong_pct=100*((steps<count)&~hit).mean(),
                        early_correct_pct=100*((steps<count)&hit).mean(),reward=(2.*hit-1-.06*(steps-1)).mean()).items():
                    assert abs(float(m[k])-v)<1e-7
                checked+=1
            for k in ('2','3','5','tau80'):
                for name in ['Shape','Anchored','History','HistoryMori','Posterior','PosteriorMori','WaitReturn']:
                    baseline=dataset[k+'_Mori'].astype(int)
                    new=dataset[k+'_'+name].astype(int)
                    before=r['pred'][r['start']+baseline-1]==r['y']
                    after=r['pred'][r['start']+new-1]==r['y']
                    dt=new-baseline
                    assert np.array_equal(before[dt==0],after[dt==0])
                    for key,mask in [('earlier',dt<0),('later',dt>0),('same',dt==0)]:
                        results.append(dict(seed=seed,budget=k,method=name,base='Mori',timing=key,
                            drawings=int(mask.sum()),stroke_change=int(dt[mask].sum()),wins=int((mask&after&~before).sum()),
                            losses=int((mask&before&~after).sum()),net_correct=int((after.astype(int)-before)[mask].sum())))
    save('extend/allocation.csv',results)
    dumpx('checked.json',dict(real_trajectory=out,metrics_recomputed=checked,geometry_check_per_seed=len(range(0,len(ix),57)),
        suffix99={str(s):[read(dir/f'freeze{s}.json')['checks']['suffix99'] for dir in [E,H]] for s in SEEDS}))
    print('recomputed',checked)
if __name__=='__main__':main()
