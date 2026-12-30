"""Finite job queue. One child at a time, retry from epoch checkpoints."""
from study.af52_plan import *
import subprocess as sp,sys,shutil,fcntl,traceback
def log(*s):print(time.strftime('%F %T'),*s,flush=True)
def gate():
    samples=[]
    while True:
        try:
            u,m=map(int,sp.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=12).split(','))
            free=shutil.disk_usage('.').free/2**30
            samples=(samples+[u])[-3:]
            log('load',u,m,round(free,2),samples)
            if m<21000 and free>6:return
        except Exception as err:log('monitor',repr(err));samples=[]
        time.sleep(10 if samples and samples[-1]<70 else 40)
def call(m,a,mode,cpu=False):
    d=ROOT/m/a;d.mkdir(exist_ok=True,parents=True)
    if not cpu:gate()
    task='af52_eval' if cpu else 'af52_train'
    cmd=[sys.executable,'-u','-m','study.'+task,m,a,mode]
    log('start',m,a,mode)
    with (d/'run.log').open('a') as f:
        print(time.ctime(),mode,file=f,flush=True)
        sp.run(cmd,stdout=f,stderr=sp.STDOUT,check=True)
    log('done',m,a,mode)
def run(m,a,until):
    d=ROOT/m/a
    if (d/'results.json').exists():return
    h=read(d/'history.json') if (d/'history.json').exists() else []
    if until==0:
        if not h and not (d/'started.json').exists() and not (d/'state.pt').exists():call(m,a,'0')
        return
    if not (d/'trained.json').exists() and (len(h)<until or until==EPOCHS):call(m,a,str(until))
    if until!=EPOCHS:return
    if not (d/'frozen.json').exists():
        if not (d/'val.npz').exists():call(m,a,'val')
        call(m,a,'freeze',True)
    if not (d/'results.json').exists():
        if not (d/'test.npz').exists():call(m,a,'test')
        call(m,a,'score',True)
def main():
    lock=(ROOT/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(ROOT/'prepared.json')['plan']==sha(ROOT/'plan.json')
    (ROOT/'queue.pid').write_text(str(os.getpid()))
    log('queue',os.getpid(),JOBS)
    # Start with a checkpoint after 12 optimizer steps in every arm. Continue; never repeat those updates.
    batches=[(0,JOBS),(1,JOBS[:12]),(EPOCHS,JOBS)]
    for until,jobs in batches:
        for m,a in jobs:
            try:run(m,a,until)
            except Exception:log('interrupted',m,a,until);traceback.print_exc()
    for retry in range(2):
        for m,a in JOBS:
            if not (ROOT/m/a/'results.json').exists():
                time.sleep(20)
                try:run(m,a,EPOCHS)
                except Exception:log('error',retry,m,a);traceback.print_exc()
    missing=[(m,a) for m,a in JOBS if not (ROOT/m/a/'results.json').exists()]
    write(dict(missing=missing,completed=len(JOBS)-len(missing)),ROOT/'finished.json')
    log('finished',missing)
if __name__=='__main__':main()
