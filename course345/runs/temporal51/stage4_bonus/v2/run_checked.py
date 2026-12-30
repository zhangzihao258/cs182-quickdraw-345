"""Local CPU runner after stage 2 delivers the two complete, matching caches."""
import sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
import os
from chain import *
from request import index_hash, tag
def inspect_cache():
    doc=read(D/'gpu_requests.json')
    assert tag(doc)==read(D/'handoff.json')['request_tag']
    cfg=doc['requests'][0]['config']
    assert cfg['vision_sha256']==HASH
    assert sha(D/'roles.csv')==read(D/'roles_audit.json')['roles_sha256']
    missing=[str(p) for s in ['train','val'] for k in ('manifest.json','index.npz','z.npy','v.npy')
             if not (p:=D/s/k).is_file()]
    if missing: raise SystemExit('Waiting for stage 2. Missing files: '+', '.join(missing))
    for s in ['train','val']:
        expected=cfg['indices'][s]
        meta=read(D/s/'manifest.json')
        assert meta['complete'] is True and meta['track']=='A' and meta['split']==s
        assert all(meta[k]==cfg[k] for k in ['layout','adapter','recipe','vision_sha256'])
        assert meta['actual_prefixes']==expected['prefixes'] and meta['n_drawings']==expected['drawings']
        with np.load(D/s/'index.npz') as a:
            assert all(a[k].dtype.kind in 'iu' for k in ('ids','y','n'))
            assert index_hash(a['ids'],a['y'],a['n'])==expected['index_sha256']
        for k,w in [('z',512),('v',345)]:
            x=np.load(D/s/(k+'.npy'),mmap_mode='r')
            assert x.dtype==np.float16 and x.shape==(expected['prefixes'],w)
def audit(path):
    r=read(path/'trn/results.json'); s=read(path/'spn/results.json')
    detail={}
    with np.load(path/'trn/predictions_private.npz') as v, np.load(path/'spn/spn_private.npz') as p:
        if path.resolve()==D/'synthetic_only':
            # The two built-in demos intentionally use unrelated tasks and labels.
            assert r['cache']=='SYNTHETIC_ORDER' and s['cache']=='SYNTHETIC_EVENT'
        else:
            assert np.array_equal(v['ids'],p['ids']) and np.array_equal(v['y'],p['y'])
            assert len(v['ids'])==12075 and digest(v['ids'].astype('<i8').tobytes())==read(S/'manifest.json')['roles']['confirmation']['sha256']
        assert r['relation_suffix99_max_diff']==s['suffix99_max_diff']==0
        y=v['y']; ix=np.arange(len(y))
        for key,row in r['budget'].items():
            t=np.minimum(v['n'],int(key))-1
            for m,acc in row['accuracy_pct'].items():
                assert np.isclose(acc,100*np.mean(v[m][ix,t]==y))
        y=p['y']
        for key,row in s['budget'].items():
            target=row['target_cal_mean']
            aligned=abs(row['mean_gap'])<=.01
            for m in ['spn','conf']:
                z=row[m]
                assert np.isclose(z['mean'],p[key+'_'+m+'_step'].mean())
                assert np.isclose(z['acc_pct'],100*np.mean(p[key+'_'+m+'_class']==y))
                aligned &= all(abs(z[f]-target)<=.01 for f in ['cal_mean','mean'])
                if 'fixed' in row: aligned &= abs(z['mean']-row['fixed']['mean'])<=.01
            detail[key]=dict(strictly_aligned=bool(aligned),spn_minus_conf_strokes=row['mean_gap'],
                spn_minus_conf_pp=row['spn_minus_conf']['delta_pp'])
    return detail
def parallel_heads(worker):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={part:pool.submit(worker,mode,part)
                 for mode,part in [('relation','trn'),('spn','spn')]}
        return {part:f.result() for part,f in futures.items()}

def main(seed):
    assert __debug__ and seed in [5511,5512,5513]
    inspect_cache()
    a=verify()
    q=D/('run'+str(seed))
    if seed!=5511: assert (D/'run5511/audit.json').is_file()
    q.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
             OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    def worker(mode,part):
        dest=q/part
        if not dest.exists():
            start=time.perf_counter()
            with (q/(part+'.log')).open('x') as log:
                subprocess.run([sys.executable,'-B','-u','-m','study.temporal51_bonus4',mode,
                    '--train',D/'train','--val',D/'val','--roles',D/'roles.csv','--seed',str(seed),
                    '--cost','0.06','--policy-epochs','16','--out',q],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
            save(q/(part+'_seconds.json'),time.perf_counter()-start)
        results=read(dest/'results.json')
        assert results['seed']==seed and results['epochs']==8 and results['batch']==256
        assert results['cache']['roles_sha256']==sha(D/'roles.csv')
        assert results['cache']['val']==read(D/'val/manifest.json') and results['cache']['train']==read(D/'train/manifest.json')
        return read(q/(part+'_seconds.json'))
    start_pair=time.perf_counter()
    times=parallel_heads(worker)
    times['pair_wall']=time.perf_counter()-start_pair
    b=read(q/'trn/results.json')['budget']['3']
    detail=audit(q)
    causal=test(net(),a,q/'trn',q/'spn')
    save(q/'audit.json',dict(seed=seed,seconds=times,causal=causal,comparison=detail,
        trn={k:b[k] for k in ('R3-R2','R3-R4','R3-R1','R3-R0')}))
if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 5511)
