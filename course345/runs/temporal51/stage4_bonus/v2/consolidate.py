"""Consolidate existing local audits without training or recalibration. Run in course345."""
import csv, json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import local_pipeline as lp
from run_checked import audit
from prepare import read,sha
def table(name,rows):
    p=D/(name+'.csv')
    with p.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def summarize():
    metrics=[]; contrasts=[]; usage=[]
    for seed in lp.SEEDS:
        d=D/f'run{seed}'
        if not (d/'audit.json').exists():break
        record=read(d/'audit.json')
        assert record['seed']==seed and record['comparison']==audit(d)
        assert record['causal']['max_abs_diff']==0 and record['causal']['state_reset']
        for head in ['trn','spn']:
            results=read(d/head/'results.json')
            assert results['cache']['roles_sha256']==sha(D/'roles.csv')
            assert results['cache']['train']==read(D/'train/manifest.json')
            assert results['cache']['val']==read(D/'val/manifest.json')
            assert results['seed']==seed and results['epochs']==8
            meta=results['cache'].get('cuda',{}).get(head,{})
            assert bool(meta)==(seed!=5511)
            usage.append(dict(seed=seed,model=head,device=meta.get('device','CPU'),
                seconds=record['seconds'][head],scope='training' if meta else 'training_and_evaluation',
                peak_allocated_MiB=meta.get('peak_allocated',0)/2**20 if meta else '',
                suffix99=results['relation_suffix99_max_diff' if head=='trn' else 'suffix99_max_diff'],
                end_to_end_diff=record['causal']['max_abs_diff'],state_reset=record['causal']['state_reset']))
            if head=='trn':continue
            for key,b in results['budget'].items():
                target=b['target_cal_mean']
                assert b['N']==12075
                aligned=record['comparison'][key]['strictly_aligned']
                for policy in ('fixed','conf','spn'):
                    if policy not in b:continue
                    r=b[policy]
                    if policy!='fixed':
                        assert np.isclose(r['fire_pct']+r['fallback_pct'],100)
                    assert np.isclose(r['early_correct_pct']+r['early_wrong_pct'],r['early_pct'])
                    metrics.append(dict(seed=seed,budget=key,N=b['N'],policy=policy,target_cal_mean=target,
                        **{k:r.get(k,'') for k in ('threshold','cal_mean','mean','acc_pct','fire_pct','fire_acc_pct',
                        'early_pct','early_correct_pct','early_wrong_pct','fallback_pct')},strict_pair_aligned=aligned))
                pair=b['spn_minus_conf']
                assert np.isclose(100*(pair['wins']-pair['losses'])/b['N'],pair['delta_pp'])
                contrasts.append(dict(seed=seed,budget=key,N=b['N'],spn_minus_conf_pp=pair['delta_pp'],
                    spn_minus_conf_strokes=b['mean_gap'],wins=pair['wins'],losses=pair['losses'],
                    ci95_low_pp=pair['ci95_pp'][0],ci95_high_pp=pair['ci95_pp'][1],
                    pair_gap_le_001=abs(b['mean_gap'])<=.01,strict_pair_aligned=aligned))
    lp.collect()
    table('spn_metrics',metrics)
    table('spn_contrasts',contrasts)
    table('execution',usage)
    if len(usage)==6:
        p=D/'pipeline.json'
        a=read(p)
        assert a['remote_supervisor']==103445
        a.update(state='complete',time=datetime.now().astimezone().isoformat(),
            gpu_complete=[f"{r['seed']}/{r['model']}" for r in usage if r['seed']!=5511],
            verified_seeds=list(lp.SEEDS))
        a.pop('gpu_reserved',None)
        tmp=p.with_suffix('.shared.tmp')
        tmp.write_text(json.dumps(a,indent=2))
        tmp.replace(p)
    print('Verified',len(usage),'model runs,',len(metrics),'SPN rows.')
if __name__=='__main__':summarize()
