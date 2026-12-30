"""Finalize seed 5511 without dispatching the two reserved GPU seeds."""
from pathlib import Path
import sys,time,psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_checked as r
import local_pipeline as pipeline
from prepare import *
d=D/'run5511'
m=read(D/'cuda_v1/cpu_handoff.json')
assert __debug__ and not (D/'run5512').exists() and not (D/'run5513').exists()
def validate_parent():
    p=psutil.Process(m['parent'])
    assert p.status()==psutil.STATUS_STOPPED and Path(p.cwd())==Path.cwd()
    assert Path(p.cmdline()[-1]).resolve()==D/'local_pipeline.py'
    return p
validate_parent()
if psutil.pid_exists(m['worker']):
    w=psutil.Process(m['worker'])
    assert abs(w.create_time()-m['started'])<1 and w.ppid()==m['parent']
    w.wait(240)
for part in ['trn','spn']:
    result=read(d/part/'results.json')
    assert result['seed']==5511 and result['epochs']==8 and result['batch']==256
    assert result['cache']['roles_sha256']==sha(D/'roles.csv')
    assert all(result['cache'][s]==read(D/s/'manifest.json') for s in ['train','val'])
assert not [c for c in validate_parent().children() if c.name().lower()=='python.exe']
r.inspect_cache()
a=verify()
b=read(d/'trn/results.json')['budget']['3']
detail=r.audit(d)
causal=r.test(net(),a,d/'trn',d/'spn')
elapsed=(d/'trn/results.json').stat().st_mtime-m['started']
times=dict(trn=elapsed,spn=read(d/'spn_seconds.json'),pair_wall=elapsed)
save(d/'trn_seconds.json',elapsed)
save(d/'audit.json',dict(seed=5511,seconds=times,clock='TRN process start to results file mtime',causal=causal,comparison=detail,
    trn={k:b[k] for k in ('R3-R2','R3-R4','R3-R1','R3-R0')}))
pipeline.collect()
print(read(d/'audit.json'),flush=True)
p=validate_parent()
p.terminate()
p.wait(timeout=10)
pipeline.status('cpu_seed_complete_gpu_queued',cpu_complete=[5511],gpu_reserved=[5512,5513],remote_supervisor=102899)
