"""One-shot local CPU consumer of the Task 2 export. Run from course345."""
import csv, hashlib, json, os, sys, time, traceback
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
import psutil
D=Path(__file__).resolve().parent
SEEDS=(5511,5512,5513)
os.environ.update(OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
def read(p):
    return json.loads(p.read_bytes())
def status(state,**details):
    row=dict(state=state,pid=os.getpid(),time=datetime.now().astimezone().isoformat(),
             parallel_heads=['trn','spn'],threads_per_head=2,serial_seeds=SEEDS,**details)
    print(json.dumps(row,ensure_ascii=True),flush=True)
    tmp=D/'pipeline.tmp'
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(D/'pipeline.json')
def inputs():
    cfg=read(D/'gpu_requests.json')['requests'][0]['config']
    found=[]
    for split,spec in cfg['indices'].items():
        loc=D/split
        try:
            meta=read(loc/'manifest.json')
            if meta.get('complete') is not True: continue
            if any((loc/(k+'.npy')).stat().st_size<spec['prefixes']*width*2+128
                   for k,width in [('z',512),('v',345)]): continue
            if (loc/'index.npz').stat().st_size==0: continue
            found.append(split)
        except (FileNotFoundError,PermissionError,json.JSONDecodeError):
            continue
    return sorted(found)
def collect():
    rows=[]
    for seed in SEEDS:
        loc=D/f'run{seed}'
        if not (loc/'audit.json').is_file(): break
        audit=read(loc/'audit.json')
        r=read(loc/'trn/results.json')['budget']['3']
        s=read(loc/'spn/results.json')['budget']['3']
        for key in ['R3-R2','R3-R4','R3-R1','R3-R0','SPN-conf']:
            pol=key=='SPN-conf'
            if pol:
                pair=s['spn_minus_conf']
                left,right=s['spn']['acc_pct'],s['conf']['acc_pct']
                l,rhs=s['spn']['mean'],s['conf']['mean']
            else:
                pair=r[key]
                left,right=[r['accuracy_pct'][k] for k in key.split('-')]
                l=rhs=r['mean_strokes']
            rows.append(dict(seed=seed,comparison=key,N=r['N'],left_pct=left,right_pct=right,
               delta_pp=pair['delta_pp'],wins=pair['wins'],losses=pair['losses'],
               ci95_low_pp=pair['ci95_pp'][0],ci95_high_pp=pair['ci95_pp'][1],
               strokes_left=l,strokes_right=rhs,gap=l-rhs,
               matched=audit['comparison']['3']['strictly_aligned'] if pol else True))
    if not rows: return
    tmp=D/'k3.tmp'
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(D/'k3.csv')
    stats={}
    for name in dict.fromkeys(r['comparison'] for r in rows):
        selected=[r for r in rows if r['comparison']==name]
        values=[r['delta_pp'] for r in selected]
        stats[name]=dict(seeds=[r['seed'] for r in selected],observed_mean_pp=mean(values),
            observed_sd_pp=stdev(values) if len(values)>1 else None,
            all_budgets_aligned=all(r['matched'] for r in selected))
    tmp.write_text(json.dumps(stats,indent=2))
    tmp.replace(D/'seed_stats.json')
def consume():
    import msvcrt
    lock=(D/'local_cpu.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    expected={p:hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [*Path('study').glob('temporal51_bonus4*.py'),*D.glob('*.py'),D/'gpu_requests.json',D/'roles.csv']}
    while True:
        have=inputs()
        if have==['train','val']:break
        status('waiting_for_stage2',complete_local_splits=have)
        time.sleep(90)
    status('verifying')
    assert __debug__ and all(hashlib.sha256(p.read_bytes()).hexdigest()==v for p,v in expected.items())
    import run_checked as run
    run.inspect_cache()
    net=run.net()
    import numpy as np
    import torch
    # Sanity check: the logits correspond to the exact same pooled vector and head.
    for s in ('train','val'):
        z,v=[np.load(D/s/(k+'.npy'),mmap_mode='r') for k in ('z','v')]
        with np.load(D/s/'index.npz') as idx:
            if s=='val':
                a=run.verify()
                chosen=a['rows'][(a['role']==0)&(a['n']>=3)][:16]
                j=((idx['n'].cumsum()-idx['n'])[chosen,None]+np.arange(3)).ravel()
                ref=np.array([173,173,309,173,0,275,293,27,1,228,284,284,173,265,139,177,28,86,173,60,60,173,7,229,60,1,1,263,150,266,173,316,105,279,294,294,60,60,21,60,60,275,150,1,0,7,0,314])
                assert np.array_equal(v[j].argmax(1),ref), 'check validation prefix order and precision'
            else:
                j=np.linspace(0,len(z)-1,256,dtype=int)
        head=net[-1][-1]
        with torch.inference_mode():
            logits=head(torch.from_numpy(z[j].astype('f'))).numpy()
        np.testing.assert_allclose(logits,v[j].astype('f'),rtol=.003,atol=.03)
    for seed in SEEDS:
        if not (D/f'run{seed}'/'audit.json').exists():
            status('running_cpu',seed=seed)
            run.main(seed)
        collect()
    status('complete',seeds=list(SEEDS))
if __name__=='__main__':
    try: consume()
    except BaseException as exc:
        if not (isinstance(exc,OSError) and exc.errno==13):
            status('stopped',reason=str(exc)[:700])
        traceback.print_exc()
        raise
