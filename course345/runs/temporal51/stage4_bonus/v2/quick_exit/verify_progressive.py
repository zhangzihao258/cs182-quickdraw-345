"""Final check of prefix invariance, per-drawing rows and run record."""
from eval_progressive import *
sys.path.insert(0,str(D))
import prepare
def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
@torch.inference_mode()
def chain():
    a=prepare.verify();cnn=prepare.net()
    rows=np.flatnonzero((a['role']==0)&(a['n']>=6))[::57][:12]
    sketches=[prepare.drawing(a,i) for i in rows]
    nets=[load_model(name+str(s)) for name in ('multi','single') for s in SEEDS]
    def run(sketches,k):
        pix=np.stack([prepare.render(d,t) for d in sketches for t in range(1,k+1)])
        f=cnn[:-1](prepare.inp(pix));z=cnn[-1][:-1](f);v=cnn[-1][-1](z)
        z,v=[x.half().float().reshape(len(rows),k,-1) for x in [z,v]]
        return [net(z,v)[0] for net in nets]
    for k in (1,2,3,5):
        original=run(sketches,k)
        for altered in [[s[:k]+[255-t for t in s[k:]] for s in sketches],[s[:k] for s in sketches],[s+[255-s[0]] for s in sketches]]:
            now=run(altered,k)
            for x,y in zip(original,now):torch.testing.assert_close(x,y,atol=0,rtol=0)
    return dict(max_error=0.,fit_drawings=len(rows),cuts=[1,2,3,5],networks=len(nets))
def main():
    d,gs=data()
    y=d['y'][gs['eval']];n=d['n'][gs['eval']]
    pairs=[];rows=[];checks=[]
    for seed in SEEDS:
        met=readcsv(V/f'metrics{seed}.csv')
        assert len(met)==26
        with np.load(V/f'private{seed}.npz') as f:
            for m in met:
                tag='_'.join([m['model'],m['budget'],m['method']])
                t=f[tag+'_step'];hit=f[tag+'_class']==y
                assert np.all((1<=t)&(t<=n))
                if m['method']=='fixed':np.testing.assert_array_equal(t,n if m['budget']=='full' else np.minimum(n,int(m['budget'])))
                for key,val in dict(acc_pct=100*hit.mean(),mean=t.mean(),early_correct_pct=100*((t<n)&hit).mean(),early_wrong_pct=100*((t<n)&~hit).mean()).items():
                    assert abs(float(m[key])-val)<1e-7
        rows.extend(met);pairs.extend(readcsv(V/f'pairs{seed}.csv'))
        checks.extend(read(V/(name+str(seed)+'.json')) for name in ['single','multi'])
    save('progressive/metrics.csv',rows)
    results=readcsv(V/'summary.csv')
    assert len(results)==26 and all(int(r['seeds'])==3 for r in results)
    assert len(pairs)==15 and all(float(r['ci_low'])<=float(r['delta_pp'])<=float(r['ci_high']) for r in pairs)
    check=chain()
    dump('progressive/checks.json',dict(real_chain=check,verified_metrics_rows=len(rows),seconds=sum(m['seconds'] for m in checks),
       parameters=checks[0]['params'],epochs=4,n_train=483000,n_eval=len(y),seeds=SEEDS,suffix99=max(m['suffix99'] for m in checks)))
    print(check)
    for k in ('1','2','3','5','full'):
        sub=[r for r in pairs if r['budget']==k]
        print(k,'multi-single',np.mean([float(r['delta_pp']) for r in sub]),'CI excludes zero',sum(float(r['ci_low'])*float(r['ci_high'])>0 for r in sub))
if __name__=='__main__':main()
