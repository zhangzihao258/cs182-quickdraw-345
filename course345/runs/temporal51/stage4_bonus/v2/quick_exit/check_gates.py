"""Diagnostic at the prespecified SPN cost. Group seeds by original drawing for intervals."""
from gates import *
sys.path.insert(0,str(D))
import prepare
def chain(d,gs):
    a=prepare.verify();model=prepare.net()
    ix=np.flatnonzero((a['role']==0)&(a['n']>=6))[::57][:12]
    original=[prepare.drawing(a,i) for i in ix]
    @torch.inference_mode()
    def render(draws,k):
        pix=np.stack([prepare.render(draw,t) for draw in draws for t in range(1,k+1)])
        f=model[:-1](prepare.inp(pix));z=model[-1][:-1](f);v=model[-1][-1](z)
        return [u.numpy().astype('f2').astype('f').reshape(len(ix),k,-1) for u in (z,v)]
    bundles={s:(reload(O/f'gates{s}.pt'),load(D/f'run{s}'/'spn'/'classifier.npz')) for s in SEEDS}
    def cached(pair,k):
        outs=[]
        for s in SEEDS:
            net,clf=bundles[s]
            x,pred=sp.observe(clf,*pair)
            features=inputs(x.reshape(-1,x.shape[-1]),pred.ravel(),np.tile(np.arange(1,k+1),len(ix)))
            out=gate_scores(net,features)
            outs.append(out)
        return outs
    for k in (1,2,3,5):
        pair=render(original,k)
        ref=cached(pair,k)
        for other in [[z[:k]+[255-u for u in z[k:]] for z in original],[z[:k] for z in original],[z+[255-z[0]] for z in original]]:
            changed=render(other,k)
            for u,v in zip(pair,changed):np.testing.assert_array_equal(u,v)
            for u,v in zip(ref,cached(changed,k)):np.testing.assert_array_equal(u,v)
    return dict(drawings=len(ix),cuts=[1,2,3,5],max_error=0.,seeds=SEEDS)
def main():
    d,gs=data()
    checks=chain(d,gs);print('real chain',checks,flush=True)
    ix=gs['eval']; y=d['y'][ix];n=d['n'][ix]
    s=[{} for _ in SEEDS];raw=[]
    with (O/'metrics.csv').open(encoding='utf-8-sig') as f:
        old={(row['seed'],row['budget'],row['method']):row for row in csv.DictReader(f)}
    for j,seed in enumerate(SEEDS):
        p=D/f'run{seed}'/'spn'
        r=replay(d,ix,load(p/'classifier.npz'))
        np.testing.assert_array_equal(y,r['y'])
        with np.load(O/f'private{seed}.npz') as stored:
            for k in BUDGETS:
                s[j][k]={}
                for name in ['Confidence','SPN','FrameExit','Mori','Correct','WaitReturn']:
                    step=stored[k+'_'+name].astype(int)
                    assert np.all((step<=n)&(step>=1))
                    hit=(r['pred'][r['start']+step-1]==y).astype('d')
                    reward=2*hit-1-.06*(step-1)
                    ref=old[(str(seed),k,name)]
                    assert abs(float(ref['mean'])-step.mean())<1e-8
                    assert abs(float(ref['acc_pct'])-hit.mean()*100)<1e-8
                    s[j][k][name]=np.stack([hit,step,reward])
                    raw.append(dict(seed=seed,budget=k,method=name,reward=reward.mean()))
    save('reward.csv',raw)
    # Each bootstrap draw resamples the 35 originals per class. The three seeds stay together.
    group=np.stack([np.flatnonzero(y==c) for c in range(345)])
    assert group.shape==(345,35)
    rng=np.random.default_rng(5511)
    rows=[];xx=[];keys=[]
    for k in BUDGETS:
        for name in ['WaitReturn','FrameExit']:
            for baseline in ['Mori','Confidence','SPN']:
                v=np.mean([a[k][name]-a[k][baseline] for a in s],axis=0)
                keys.append((k,name,baseline));xx.extend([v[0]*100,v[1],v[2]])
    x=np.ascontiguousarray(np.stack(xx),dtype='f')
    draws=[]
    for i in range(30):
        w=rng.multinomial(35,np.full(35,1/35),(100,345)).reshape(100,-1).astype('f')
        draws.append(w@x[:,group.ravel()].T/len(y))
    intervals=np.quantile(np.vstack(draws),[.025,.975],axis=0)
    for j,(k,name,base) in enumerate(keys):
        row=dict(budget=k,method=name,base=base)
        for h,metric in enumerate(['raw_delta_pp','step_gap','reward_delta']):
            i=j*3+h
            row.update({metric:xx[i].mean(),metric+'_low':intervals[0,i],metric+'_high':intervals[1,i]})
        rows.append(row)
        if name=='WaitReturn' and base=='Mori':print(k,*(round(v,5) for v in list(row.values())[3:]))
    save('paired_across_seeds.csv',rows)
    dump('checks.json',dict(real_chain=checks,fit_only=True,rows_replayed=len(raw),reward_formula='2*correct-1-0.06*(strokes-1)',
        intervals='3000 within-class bootstrap samples, paired by original, seeds averaged before resampling. Descriptive, reused eval.'))
if __name__=='__main__':main()
