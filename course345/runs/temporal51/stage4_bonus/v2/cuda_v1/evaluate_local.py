"""Re-evaluate GPU weights via the unmodified CPU reference. Only use verified outputs."""
import sys, time, json
from pathlib import Path
from unittest.mock import patch
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent))
import run_checked as r
import local_pipeline as lp
from prepare import *
from chain import test,load,tr,sp
def evaluate(seed):
    assert seed in (5512,5513) and __debug__
    folder=O/f'run{seed}'
    q=D/f'run{seed}'
    assert not q.exists()
    r.inspect_cache()
    info={}
    for mode,names in [('spn',['classifier','actor']),('trn',['R1','R2','R3','R4'])]:
        src=folder/mode
        a=read(src/'done.json')
        assert a['mode']==mode and a['seed']==seed and a['epochs']==8 and a['batch']==256 and not a['tf32']
        assert a['trainer_sha'] in {sha(O/'train_gpu.py'),sha(O/'train_paced.py')} and 'L40S' in a['device']
        if a['trainer_sha']==sha(O/'train_paced.py'):
            assert a['duty_sleep_s']>=4*a['duty_active_s']-1e-5
            assert a['peak_allocated']<=9*2**30
        if mode=='spn': assert a['policy_epochs']==16 and a['cost']==.06
        for k in names:
            assert sha(src/(k+'.npz'))==a['files'][k+'.npz']
            assert all(np.isfinite(x).all() for x in load(src,k))
        info[mode]=a
    a=verify()
    val,m=tr.load_data(D/'val','val','all')
    gs=tr.roles(val,D/'roles.csv','both')
    assert np.array_equal(val['ids'][gs['eval']],a['ids'][a['role']==3])
    meta=dict(train=read(D/'train/manifest.json'),val=m,roles_sha256=sha(D/'roles.csv'),
        counts={k:len(v) for k,v in gs.items()},cuda=info)
    tic=time.perf_counter()
    dense=dict(val,**{k:tr.Three(val[k],val['n']) for k in ('z','v')})
    def frozen_rel(train,mode,*args):
        assert train is None
        return load(folder/'trn',mode)
    with patch.object(tr,'rel_train',frozen_rel):
        tr.run(None,dense,gs,q/'trn','relation',seed,8,256,meta)
    with patch.object(sp,'learn_lstm',return_value=load(folder/'spn','classifier')),patch.object(
            sp,'train_policy',return_value=load(folder/'spn','actor')):
        sp.run_spn(None,val,gs,q/'spn',seed,8,256,meta,16,.06)
    b=read(q/'trn/results.json')['budget']['3']
    detail=r.audit(q)
    causal=test(net(),a,q/'trn',q/'spn')
    elapsed={k:v['seconds'] for k,v in info.items()}
    elapsed['local_eval_and_checks']=time.perf_counter()-tic
    save(q/'audit.json',dict(seed=seed,seconds=elapsed,causal=causal,comparison=detail,
        trn={k:b[k] for k in ('R3-R2','R3-R4','R3-R1','R3-R0')}))
    lp.collect()
if __name__=='__main__': evaluate(int(sys.argv[1]))
