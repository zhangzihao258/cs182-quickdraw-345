"""Task 4 per-batch duty limiter. Never changes settings of other GPU clients."""
import os, time, subprocess, json, hashlib, sys, fcntl
from pathlib import Path
O=Path(__file__).resolve().parent
ROOT=O.parents[4]
cfg=json.loads((O/'gpu_heads_shared.json').read_bytes())
assert hashlib.sha256((O/'gpu_heads_shared.json').read_bytes()).hexdigest()=='816ccbc07bf4ac488b44ba5b09e90a442c570ddd6c4cf6d8274b01130cb9d4fd'
assert cfg['approved'] and cfg['shared'] and cfg['seeds']==[5512,5513]
ratio=cfg['throttle']['max_duty_fraction']
class Pace:
    def __init__(self):
        self.active=self.sleep=self.last=self.n=0
        self.t=None
        self.context=None
    def poll(self):
        import torch
        if time.monotonic()-self.last<2:return
        self.last=time.monotonic()
        started=self.last; count=0; paused=False
        while True:
            peak=torch.cuda.max_memory_reserved()/2**20
            if peak>9216:raise RuntimeError('allocator cap')
            if os.getppid()!=int(os.environ['HEADS_SUPERVISOR']):raise RuntimeError('parent changed')
            for name in cfg['locks_in_order']:
                with (ROOT/name).open('rb') as f:
                    try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    raise RuntimeError('missing scheduler lock')
            for name in cfg['preflight']['check_other_locks']:
                p=ROOT/name
                if p.exists():
                    with p.open('rb') as f:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            try:
                info=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=2)
                u,free,mode=info.strip().split(',')
                u,free=int(u),int(free)
            except (ValueError,subprocess.SubprocessError,OSError):
                u=free=None
            print('duty',self.n,round(self.active,3),round(self.sleep,3),'GPU_pct',u,'free_MiB',free,'peak_reserved_MiB',round(peak),flush=True)
            if u is not None and (u>=85 or free<16384 or mode.strip()!='Default'):
                raise RuntimeError('severe GPU pressure')
            if not paused and u is not None and u<65 and free>=20480:return
            if not paused:print('yield GPU',flush=True)
            paused=True
            count=count+1 if u is not None and u<=40 and free>=24576 else 0
            if count>=3:
                self.last=time.monotonic()
                return
            if time.monotonic()-started>=30:raise RuntimeError('persistent GPU pressure')
            time.sleep(2)
    def begin(self):
        self.poll()
        self.t=time.perf_counter()
    def end(self):
        import torch
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-self.t
        self.active+=elapsed; self.n+=1
        wait=elapsed*(1/ratio-1)
        time.sleep(wait)
        self.sleep+=wait
        self.t=None
    def batches(self,it):
        for v in it:
            self.begin()
            yield v
            self.end()
    def save(self,kind,seed,ep,step,params,optimizer,rng,extra=None):
        self.context=(kind,seed,ep,step,params,optimizer,rng,extra)
    def preserve(self):
        if not self.context:return
        import torch
        kind,seed,ep,step,params,optimizer,rng,extra=self.context
        values=params.state_dict() if hasattr(params,'state_dict') else [p.detach() for p in params]
        path=O/f'interrupted_{seed}_{kind}.pt'
        with path.open('xb') as f:
            torch.save(dict(kind=kind,seed=seed,epoch=ep,step=step,weights=values,
                  optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,extra=extra),f)
pace=Pace()
