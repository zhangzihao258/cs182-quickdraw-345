"""Local Task 4, evaluation only. Run from course345 with two BLAS threads."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
from study import temporal51_bonus4 as tr, temporal51_bonus4_spn as sp
O=D/'early_and_final'
def read(path):return json.loads(path.read_bytes())
def load(path):
    with np.load(path) as a:return [a[k] for k in a.files]
def save(name,rows):
    p=O/name
    with p.with_suffix('.tmp').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def rolling(p,z,v):
    # Each column j uses only the cumulative images at j-2, j-1 and j.
    # For the first two strokes use the original head's causal output slots.
    n=len(z)
    pad=lambda x:np.concatenate([np.zeros((n,2,x.shape[-1]),dtype=x.dtype),x],axis=1)
    zp,vp=pad(z),pad(v)
    out=[]
    for j in range(z.shape[1]):
        if j<2:
            # Right pad unavailable slots with zeros, never future observations.
            slots=lambda x:np.pad(x[:,:j+1],((0,0),(0,2-j),(0,0)))
            a,b=slots(z),slots(v)
        else:a,b=zp[:,j:j+3],vp[:,j:j+3]
        h=tr.relation(p,a,b,'R3')[0][:,min(j,2)]
        out.append(h)
    return np.stack(out,axis=1)
def causal(params,clf,actor,z,v):
    def run(z,v):
        r=rolling(params,z,v)
        x,y=sp.observe(clf,z,v)
        return (r,tr.soft(r).max(-1)>=.8,x,y,sp.actor(actor,x)[0])
    original=run(z,v)
    for cut in (1,2,3,5,7):
        a=z.copy();b=v.copy();a[:,cut:]=99;b[:,cut:]=99
        for before,after in zip(original,run(a,b)):
            np.testing.assert_array_equal(before[:,:cut],after[:,:cut])
    return 0.
def main():
    assert __debug__
    O.mkdir(exist_ok=True)
    d,m=tr.load_data(D/'val','val','all')
    assert m['recipe']=='long50_gray128_G_only_seed42_epoch50'
    assert hashlib.sha256((D/'roles.csv').read_bytes()).hexdigest()==read(D/'roles_audit.json')['roles_sha256']
    g=tr.roles(d,D/'roles.csv','both')
    ix=g['eval'];assert len(ix)==12075
    n=d['n'][ix].astype(int); y=d['y'][ix];end=n.cumsum()-1;start=end-n+1
    assert np.all(np.bincount(y)==35)
    idx=np.arange(n.sum())+np.repeat((d['n'].cumsum()-d['n'])[ix]-start,n)
    z=d['z'][idx].astype('f');v=d['v'][idx].astype('f')
    base=v.argmax(-1);confidence=tr.soft(v).max(-1)
    r=np.flatnonzero(n>=8)[:128];j=start[r,None]+np.arange(8)
    rows=[];paired=[];checks={}
    for seed in (5511,5512,5513):
        q=D/f'run{seed}';s=q/'spn';t=q/'trn'
        prior=read(s/'results.json')
        assert prior['cache']['val']==m
        assert read(q/'audit.json')['causal']['max_abs_diff']==0
        clf=load(s/'classifier.npz'); actor=load(s/'actor.npz'); params=load(t/'R3.npz')
        checks[seed]=causal(params,clf,actor,z[j],v[j])
        l=sp.replay(d,ix,clf,256); lp=l['pred']; lc=l['x'][:,-2]
        score=sp.actor(actor,l['x'])[0]
        assert np.array_equal(start,l['start']) and np.array_equal(end,l['end'])
        rp=np.empty_like(lp);rc=np.empty_like(lc)
        for sl in tr.batches(len(n),256):
            # Evaluate by active time step. n only controls offline replay.
            for length in np.unique(n[sl]):
                sub=start[sl][n[sl]==length,None]+np.arange(length)
                logits=rolling(params,z[sub],v[sub])
                rp[sub]=logits.argmax(-1);rc[sub]=tr.soft(logits).max(-1)
        with np.load(t/'predictions_private.npz') as orig:
            np.testing.assert_array_equal(orig['ids'],d['ids'][ix])
            a,b=np.nonzero(np.arange(3)<n[:,None])
            np.testing.assert_array_equal(rp[start[a]+b],orig['R3'][a,b])
            np.testing.assert_array_equal(base[start[a]+b],orig['R0'][a,b])
        def record(name,policy,pred,at,score=None,threshold=None):
            early=at<end;ok=pred[at]==y
            fire=score[at]>=threshold if threshold is not None else None
            assert ((start<=at)&(at<=end)).all()
            rows.append(dict(seed=seed,model=name,policy=policy,N=len(n),
                mean_strokes=(at-start+1).mean(),acc_pct=ok.mean()*100,
                early_pct=100*early.mean(),early_correct_pct=100*(ok&early).mean(),
                early_wrong_pct=100*(~ok&early).mean(),fire_pct=None if fire is None else fire.mean()*100,
                fire_acc_pct=None if fire is None or not fire.any() else ok[fire].mean()*100,
                fallback_pct=None if fire is None else 100*(~fire).mean(),
                threshold=threshold))
        for name,pred,conf in [('ResNet18',base,confidence),('TRN_R3',rp,rc),('LSTM',lp,lc)]:
            for k in (1,2,3,5):
                record(name,'k'+str(k),pred,np.minimum(start+k-1,end))
            record(name,'full',pred,end)
            record(name,'conf80',pred,sp.first(conf,.8,start,end),conf,.8)
            if name!='ResNet18':
                delta=tr.pair(pred[end],base[end],y,seed)
                paired.append(dict(seed=seed,model=name,baseline='ResNet18',policy='full',
                  wins=delta['wins'],losses=delta['losses'],delta_pp=delta['delta_pp'],
                  ci95_low_pp=delta['ci95_pp'][0],ci95_high_pp=delta['ci95_pp'][1]))
        with np.load(s/'spn_private.npz') as orig:
            np.testing.assert_array_equal(orig['ids'],d['ids'][ix])
            for k,entry in prior['budget'].items():
                for name,sc in [('conf',lc),('spn',score)]:
                    th=entry[name]['threshold']
                    at=sp.first(sc,th,start,end)
                    np.testing.assert_array_equal(orig[f'{k}_{name}_step'],at-start+1)
                    np.testing.assert_array_equal(orig[f'{k}_{name}_class'],lp[at])
                    if k=='tau80' and name=='conf':continue
                    record('LSTM',name+'_match_'+k,lp,at,sc,th)
                    assert abs(rows[-1]['acc_pct']-entry[name]['acc_pct'])<1e-8
        print(seed,'prefix replay and suffix99 OK',flush=True)
    means=[]
    for row in rows[:len(rows)//3]:
        group=[r for r in rows if (r['model'],r['policy'])==(row['model'],row['policy'])]
        assert len(group)==3
        means.append(dict(model=row['model'],policy=row['policy'],N=len(y),seeds=len(group),
            **{key:np.mean([r[key] for r in group]) if row[key]!=None else None for key in list(row)[4:-1]},
            acc_sd_pp=np.std([r['acc_pct'] for r in group],ddof=1)))
    save('per_seed.csv',rows);save('mean.csv',means);save('final_vs_backbone.csv',paired)
    (O/'checks.json').write_text(json.dumps(dict(suffix99=checks,drawings=len(r),cuts=[1,2,3,5,7],
        original_prefixes_match=True,prior_stopping_replayed=True,roles='eval only',recipe=m['recipe'],
        trn='After stroke 3 apply the frozen R3 to the last three cumulative images. Extrapolation only.',
        full='Read prediction at natural end offline, no online end flag. SPN and confidence share LSTM.',
        aggregation='Unweighted mean of three seeds on the same 12075 drawings. See spn_contrasts.csv for alignment.'),indent=2))
    for r in means:
        print(r['model'],r['policy'],*[round(r[k],4) for k in ['mean_strokes','acc_pct','early_pct','early_correct_pct','early_wrong_pct']])
if __name__=='__main__':main()
