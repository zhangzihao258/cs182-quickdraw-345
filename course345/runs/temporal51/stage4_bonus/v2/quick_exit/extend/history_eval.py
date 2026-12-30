from history_fit import *
def csvx(name,rows):save('extend/history/'+name,rows)
def evaluate():
    start=time.perf_counter()
    d,gs=data();a=prepare.verify();ev=make_geom(a,3)
    assert all((H/f'freeze{seed}.json').exists() for seed in SEEDS)
    metrics=[];pairs=[];trials=[]
    for seed in SEEDS:
        fr=read(E/f'freeze{seed}.json');clf,old=frozen(seed)
        assert fr['model']==sha(E/f'model{seed}.pt') and fr['code']==sha(E/'fit_shape.py')
        assert fr['old']==sha(O/f'freeze{seed}.json') and fr['checks']['suffix99']==0
        r=make(d,gs,'eval',clf,ev)
        net=restore(seed)
        hh=read(H/f'freeze{seed}.json')
        assert hh['model']==sha(H/f'hist{seed}.pt') and hh['table']==sha(H/f'table{seed}.npy')
        assert hh['code']==sha(E/'history_fit.py') and hh['checks']['suffix99']==0
        ctx,order=meta_for(r,d,gs['eval'],clf)
        new=history_scores(r,ev[1],ctx,order,restore_hist(seed))
        anchors=scores(r,ev[1],net)
        logits=gate_scores(reload(O/f'gates{seed}.pt'),r['features'])
        allscores=dict(Mori=r['mori'],Confidence=r['confidence'],WaitReturn=logits[:,2:],**anchors,**new)
        trial={};priv={}
        with np.load(O/f'private{seed}.npz') as previous, np.load(E/f'private{seed}.npz') as prior:
            for k in BUDGETS:
                ref=mean(r,fixed(r,k));trial[k]={};met={}
                for name,zz in allscores.items():
                    s=select(zz,k)
                    entry=(hh if name in new else fr if name in anchors else old)['thresholds'][k][name]
                    at=first(r,s,entry['threshold'])
                    t=at-r['start']+1
                    assert ((t>=1)&(t<=r['n'])).all()
                    if name not in new:np.testing.assert_array_equal(t,prior[k+'_'+name])
                    pred=r['pred'][at]
                    hit=(pred==r['y']).astype('d')
                    priv[k+'_'+name]=t.astype('i2')
                    meta=stats(seed,k,name,r,at,s,entry)
                    meta['reward']=float(np.mean(2*hit-1-.06*(t-1)))
                    meta['target_gap']=meta['mean']-entry['target']
                    meta['fixed_gap']=meta['mean']-ref
                    meta['on_target']=all([abs(entry['cal_mean']-entry['target'])<=.01,
                        abs(meta['target_gap'])<=.01,k=='tau80' or abs(meta['fixed_gap'])<=.01])
                    met[name]=meta;metrics.append(meta)
                    trial[k][name]=(pred,hit,t)
                for name in new:
                    for base in ['Mori','WaitReturn','Confidence','Shape','Anchored','Posterior','PosteriorMori']:
                        if name==base:continue
                        p,h,t=trial[k][name];p0,h0,t0=trial[k][base]
                        stat=tr.pair(p,p0,r['y'],seed)
                        gap=float((t-t0).mean())
                        strict=abs(gap)<=.01 and met[name]['on_target'] and met[base]['on_target']
                        pairs.append(dict(seed=seed,budget=k,method=name,base=base,gap=gap,
                          delta_pp=stat['delta_pp'],ci_low=stat['ci95_pp'][0],ci_high=stat['ci95_pp'][1],
                          wins=stat['wins'],losses=stat['losses'],reward_delta=met[name]['reward']-met[base]['reward'],
                          pair_within_001=abs(gap)<=.01,strict=strict))
        np.savez_compressed(H/f'private{seed}.npz',**priv)
        trials.append(trial)
        print('prior stops verified',seed,round(time.perf_counter()-start,2),flush=True)
    csvx('metrics.csv',metrics);csvx('paired.csv',pairs)
    rows=[]
    for k in BUDGETS:
        for name in allscores:
            sub=[m for m in metrics if m['budget']==k and m['method']==name]
            row=dict(budget=k,method=name,**{f:np.mean([v[f] for v in sub]) for f in
               ['mean','acc_pct','early_pct','early_correct_pct','early_wrong_pct','trigger_pct','trigger_acc_pct','fallback_pct','reward']},
               acc_sd=np.std([v['acc_pct'] for v in sub],ddof=1),strict_vs_mori=sum(p['strict'] for p in pairs if p['budget']==k and p['method']==name and p['base']=='Mori') if name in new else '')
            rows.append(row)
            print(k,name,*(round(row[f],4) for f in ['mean','acc_pct','early_wrong_pct']),row['strict_vs_mori'])
    csvx('summary.csv',rows)
    grouped=[];keys=[]
    for k in BUDGETS:
        for name in new:
            for base in ['Mori','WaitReturn','Shape','Anchored','Posterior','PosteriorMori']:
                if name==base:continue
                v=np.array([np.stack([t[k][name][i]-t[k][base][i] for i in [1,2]]) for t in trials]).mean(0)
                keys.append((k,name,base));grouped.extend([100*v[0],v[1],2*v[0]-.06*v[1]])
    group=np.stack([np.flatnonzero(r['y']==c) for c in range(345)])
    assert group.shape==(345,35)
    mat=np.ascontiguousarray(np.stack(grouped)[:,group.ravel()].T,dtype='f')
    rng=np.random.default_rng(5511)
    tot=[]
    for _ in range(30):
        w=rng.multinomial(35,np.full(35,1/35),(100,345)).reshape(100,-1).astype('f')
        tot.append(w@mat/len(mat))
    ci=np.quantile(np.vstack(tot),[.025,.975],axis=0)
    combined=[]
    for j,(k,name,base) in enumerate(keys):
        row=dict(budget=k,method=name,base=base)
        for offset,metric in enumerate(['delta_pp','gap','reward_delta']):
            index=j*3+offset
            row.update({metric:grouped[index].mean(),metric+'_low':ci[0,index],metric+'_high':ci[1,index]})
        combined.append(row)
    csvx('paired_seeds.csv',combined)
    print('seconds',time.perf_counter()-start)
if __name__=='__main__':evaluate()
