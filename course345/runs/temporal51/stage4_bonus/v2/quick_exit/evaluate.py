from gates import *
def stats(seed,k,name,r,at,z,meta):
    end=r['end'];pred=r['pred'][at];hit=pred==r['y'];early=at<end
    m=mean(r,at);fire=None if z is None else z[at]>=meta['threshold']
    return dict(seed=seed,budget=k,method=name,N=len(at),target_cal=meta.get('target'),
        threshold=meta.get('threshold'),cal_mean=meta.get('cal_mean'),mean=m,acc_pct=100*hit.mean(),
        early_pct=100*early.mean(),early_correct_pct=100*(hit&early).mean(),early_wrong_pct=100*(~hit&early).mean(),
        trigger_pct=100*fire.mean() if fire is not None else None,trigger_acc_pct=100*hit[fire].mean() if fire is not None and fire.any() else None,
        fallback_pct=100*(~fire).mean() if fire is not None else None)
def evaluate():
    tic=time.perf_counter()
    d,gs=data();metrics=[];pairs=[]
    for seed in SEEDS:
        q=D/f'run{seed}'/'spn';clf=load(q/'classifier.npz');actor=load(q/'actor.npz')
        fr=read(O/f'freeze{seed}.json')
        assert fr['gate_sha']==sha(O/f'gates{seed}.pt') and fr['classifier']==sha(q/'classifier.npz')
        assert fr['source']==sha(O/'gates.py') and fr['checks']['suffix99_max_diff']==0.
        r=replay(d,gs['eval'],clf);attach(r)
        z=score(r,reload(O/f'gates{seed}.pt'),actor)
        metrics.append(stats(seed,'full','full',r,r['end'],None,{}))
        with np.load(q/'spn_private.npz') as f:
            np.testing.assert_array_equal(f['ids'],r['ids'])
            np.testing.assert_array_equal(f['y'],r['y'])
            saved={}
            for k in BUDGETS:
                threshold=fr['thresholds'][k]
                ref=fixed(r,k);target=mean(r,ref)
                if k!='tau80':metrics.append(stats(seed,k,'fixed',r,ref,None,{}))
                picks={};res={}
                for name,zz in z.items():
                    s=select(zz,k);meta=threshold[name]
                    picks[name]=at=first(r,s,meta['threshold'])
                    res[name]=stats(seed,k,name,r,at,s,meta)
                    metrics.append(res[name])
                    assert np.all((at>=r['start'])&(at<=r['end']))
                    if name in ('Confidence','SPN'):
                        pre=k+'_'+('conf' if name=='Confidence' else 'spn')
                        np.testing.assert_array_equal(f[pre+'_step'],at-r['start']+1)
                        np.testing.assert_array_equal(f[pre+'_class'],r['pred'][at])
                    saved[k+'_'+name]=(at-r['start']+1).astype('i2')
                for name in ['FrameExit','Correct','WaitReturn','SPN','Mori']:
                    for base in ['Mori','Confidence','SPN']:
                        if name==base:continue
                        a,b=picks[name],picks[base]
                        delta=tr.pair(r['pred'][a],r['pred'][b],r['y'],seed)
                        gap=float(np.mean(a-b))
                        pair=abs(gap)<=.01
                        strict=pair and all(abs(res[m]['cal_mean']-res[m]['target_cal'])<=.01
                            and abs(res[m]['mean']-res[m]['target_cal'])<=.01
                            and (k=='tau80' or abs(res[m]['mean']-target)<=.01) for m in [name,base])
                        pairs.append(dict(seed=seed,budget=k,method=name,base=base,delta_pp=delta['delta_pp'],
                            step_gap=gap,wins=delta['wins'],losses=delta['losses'],ci_low=delta['ci95_pp'][0],
                            ci_high=delta['ci95_pp'][1],pair_within_001=pair,strict=strict))
            np.savez_compressed(O/f'private{seed}.npz',**saved)
        print(seed,'baselines reproduced',flush=True)
    save('metrics.csv',metrics);save('paired.csv',pairs)
    summary=[]
    for k in (*BUDGETS,'full'):
        for name in dict.fromkeys(x['method'] for x in metrics if x['budget']==k):
            rows=[x for x in metrics if x['budget']==k and x['method']==name]
            assert len(rows)==3
            summary.append(dict(budget=k,method=name,**{v:float(np.mean([a[v] for a in rows])) if rows[0][v] is not None else None
                 for v in ['mean','acc_pct','early_pct','early_correct_pct','early_wrong_pct','trigger_pct','trigger_acc_pct','fallback_pct']},
                 acc_sd_pp=float(np.std([x['acc_pct'] for x in rows],ddof=1))))
    save('summary.csv',summary)
    print('evaluation seconds',time.perf_counter()-tic)
    for row in summary:
        print(row['budget'],row['method'],*(round(row[k],4) for k in ['mean','acc_pct','early_wrong_pct']))
if __name__=='__main__':evaluate()
