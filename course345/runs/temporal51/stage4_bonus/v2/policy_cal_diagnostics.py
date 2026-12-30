"""Frozen Task 4 diagnostic. Only cal. Integrate Bernoulli rollouts exactly over each trajectory."""
import numpy as np, json, csv, sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
from study import temporal51_bonus4 as tr, temporal51_bonus4_spn as sp
def load(p):
    with np.load(p) as a:return [a[k] for k in a.files]
def avg(x):return round(float(np.mean(x)),6)
d,m=tr.load_data(D/'val','val','all')
g=tr.roles(d,D/'roles.csv','both')
assert len(g['cal'])==13800
summary=[]
for i in (5511,5512,5513):
    q=D/f'run{i}'/'spn'
    prev=json.loads((q/'results.json').read_bytes())
    assert m==prev['cache']['val']
    r=sp.replay(d,g['cal'],load(q/'classifier.npz'),256)
    a=sp.actor(load(q/'actor.npz'),r['x'])[0].astype(float)
    c=r['x'][:,-2];n=r['n']; b=r['start'];e=r['end']
    hit=r['pred']==np.repeat(r['y'],n)
    # At end of input an answer is returned with certainty.
    stay=np.ones(len(n));expected=np.zeros(len(n));correct=np.zeros(len(n))
    for t in range(int(n.max())):
        j=np.where(n>t)[0]; k=b[j]+t
        expected[j]+=stay[j]
        p=np.where(k==e[j],1.,a[k])
        correct[j]+=stay[j]*p*hit[k]
        stay[j]*=1-p
    assert not np.any(stay)
    row=dict(seed=i,n=len(n),full_mean=avg(n),full_acc=avg(hit[e]),full_reward=avg(2.*hit[e]-1-.06*(n-1)),
        sampled_mean=avg(expected),sampled_acc=avg(correct),sampled_reward=avg(2*correct-1-.06*(expected-1)),
        median_p1=float(np.median(a[b])),median_p_all=float(np.median(a)),pct_p_above_half=avg(100*(a>=.5)))
    for name,score in [('spn',a),('conf',c)]:
        for target in ('3','tau80'):
            md=prev['budget'][target][name]
            th=md['threshold']
            ix=sp.first(score,th,b,e)
            assert abs(avg(ix-b+1)-md['cal_mean'])<1e-6
            prefix=name+target+'_'
            early=ix<e
            row.update({prefix+'threshold':th,prefix+'acc':avg(hit[ix]),prefix+'mean':avg(ix-b+1),
                        prefix+'reward':avg(2.*hit[ix]-1-.06*(ix-b)),
                        prefix+'early_acc':avg(hit[ix[early]]),prefix+'first_rate':avg(score[b]>=th),
                        prefix+'first_trigger_acc':avg(hit[b][score[b]>=th]),prefix+'first_trigger_mean_conf':avg(c[b][score[b]>=th])})
    summary.append(row)
    print(i,[(k,round(v,7)) for k,v in row.items() if 'tau80' not in k])
with (D/'early_and_final'/'policy_cal_diagnostics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(summary[0]));w.writeheader();w.writerows(summary)
