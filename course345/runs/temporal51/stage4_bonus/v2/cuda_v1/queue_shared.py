"""Single-use Task 2 admission. Wait without holding a GPU context."""
from share_guard import cfg
import sys,os,time,fcntl,subprocess,hashlib,json,shutil,contextlib
from pathlib import Path
from datetime import datetime
O=Path(__file__).resolve().parent
D=O.parent
ROOT=O.parents[4]
B=ROOT/'runs/temporal51/stage2_baseline'
assert __debug__ and O==ROOT/'runs/temporal51/stage4_bonus/v2/cuda_v1'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def status(phase,**kw):
    data=dict(phase=phase,time=datetime.now().astimezone().isoformat(),pid=os.getpid(),**kw)
    print(json.dumps(data),flush=True)
    tmp=O/'state.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(O/'state.json')
receipt=read(O/'gpu_heads_receipt.json')
assert sha(O/'gpu_heads_receipt.json')=='c0ca645f9477cdf0933cbe1cf08652356b9fb48eea4b30b668e2b52a42b2d6a6'
assert receipt['approved'] and receipt['direct_launch_allowed'] and receipt['seeds']==[5512,5513]
assert cfg['supersedes_receipt_sha256']==sha(O/'gpu_heads_receipt.json')
assert cfg['verified']==receipt['verified']==read(D/'stage2_receipt.json')['verified']
receipt=cfg
def validate():
    for s in ('train','val'):
        for file,h in receipt['verified'][s]['sha256'].items():
            assert sha(D/s/file)==h
    assert sha(B/'data/tune.ids')=='4c5008781a2f8c16f7938cb3334bfbe9e2cc22003fed27dba7d473e794acf025'
def lock(f,shared=False):
    fcntl.flock(f,(fcntl.LOCK_SH if shared else fcntl.LOCK_EX)|fcntl.LOCK_NB)
def check():
    for name in receipt['preflight']['check_other_locks']:
        p=ROOT/name
        if p.exists():
            with p.open('rb') as f: lock(f,True)
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().split(bytes([0]))
        except OSError:continue
        if any(a.endswith((b'/run_bench.py',b'/sx54_train.py',b'/sx54_queue.sh')) or a in
               (b'study.af52_train',b'study.af52_queue',b'study.af52_eval',b'study.temporal51_baseline_queue',
                b'study.temporal51_baseline_extra',b'study.temporal51_bonus4_export') for a in args):
            return 'active job '+p.parent.name
    if shutil.disk_usage(D).free < 1.5*2**30:return 'disk'
    def smi(field):
        return subprocess.check_output(['nvidia-smi','--query-'+field,'--format=csv,noheader,nounits'],text=True,timeout=20).strip()
    name,util,used,free=smi('gpu=name,utilization.gpu,memory.used,memory.free').split(',')
    mode=smi('gpu=compute_mode')
    print('preflight',name,util,used,free,mode,flush=True)
    if mode!='Default' or 'L40S' not in name or int(util)>45 or int(used)>2048 or int(free)<32768:
        return (name,util,used,free,mode)
    return None
def train():
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',NVIDIA_TF32_OVERRIDE='0')
    env.pop('PYTHONPATH',None)
    env['HEADS_SUPERVISOR']=str(os.getpid())
    cmd=[sys.executable,'-Bu','train_paced.py']
    status('cuda_check')
    subprocess.run(cmd+['check'],env=env,cwd=O,check=True)
    with (O/'cuda_verified.json').open('x') as f:
        json.dump(dict(trainer=sha(O/'train_paced.py'),passed=True),f)
    for m in ['trn','spn']:
        with (O/(m+'.log')).open('x') as log:
            p=subprocess.Popen(cmd+[m],cwd=O,env=env,stdout=log,stderr=subprocess.STDOUT)
            status('training',head=m,worker=p.pid,duty_limit=0.2)
            rc=p.wait()
            if rc:raise RuntimeError((m,rc))
    for seed in receipt['seeds']:
        for m in ['trn','spn']:
            d=O/f'run{seed}'/m
            for k,h in read(d/'done.json')['files'].items(): assert sha(d/k)==h
def main():
    while True:
        try:
            with contextlib.ExitStack() as stack:
                for k in receipt['locks_in_order']:lock(stack.enter_context((ROOT/k).open('rb')))
                reason=check()
                if not reason:
                    validate()
                    for j in range(3):
                        if j:time.sleep(3)
                        reason=check()
                        if reason:break
                if not reason:
                    with (O/'admitted.json').open('x') as f:json.dump({'time':time.time(),'pid':os.getpid()},f)
                    train()
                    break
        except BlockingIOError:
            if (O/'admitted.json').exists():raise
            reason='busy lock'
        status('waiting',blocker=reason)
        time.sleep(30)
    status('complete',locks_released=True)
if __name__=='__main__':
    with (O/'local.lock').open('a') as singleton:
        lock(singleton)
        assert not (O/'admitted.json').exists()
        assert not any(O.glob('run55*')) and read(O/'state.json')['phase']=='waiting'
        try:main()
        except BaseException as e:
            status('failed',error=str(e),locks_released=True)
            raise
