"""Produce runnable source with the existing training math and an amended resource policy."""
from pathlib import Path
import zipfile,hashlib
O=Path(__file__).resolve().parent
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
def write(name):
    compile(s,name,'exec')
    (O/name).write_bytes(s.encode())
s=(O/'train_gpu.py').read_text()
sub('import numpy as np','import numpy as np\nfrom share_guard import pace')
sub('d[k]=torch.from_numpy(x).to(dev)',"""d[k]=torch.empty(x.shape,dtype=torch.float16,device=dev)
        for i in pace.batches(range(0,len(x),32768)):
            d[k][i:i+32768].copy_(torch.from_numpy(x[i:i+32768]))""")
sub('    lengths=tensor','    pace.begin()\n    lengths=tensor')
sub("    for mode in ['R1','R2','R3','R4']:","    pace.end()\n    for mode in ['R1','R2','R3','R4']:")
sub("            for s in tr.batches(len(z),256):","            for s in pace.batches(tr.batches(len(z),256)):")
sub("                count+=1","                count+=1\n                pace.save(mode,seed,ep,count,p,o,rng,perm.bit_generator.state)")
sub("        for r,j in sp.packed(d,np.arange(len(d['n'])),256,rng):","        for batch,(r,j) in enumerate(pace.batches(sp.packed(d,np.arange(len(d['n'])),256,rng))):")
sub('            o.step();total+=loss.detach()*len(r)','            o.step();total+=loss.detach()*len(r)\n            pace.save("lstm",seed,ep,batch+1,net,o,rng)')
sub('        for r,j in sp.packed(val,rows,256):','        for r,j in pace.batches(sp.packed(val,rows,256)):')
sub('        for sl in tr.batches(len(n),256):','        for sl in pace.batches(tr.batches(len(n),256)):')
sub('            baseline=.95*baseline+.05*reward.mean()', '            baseline=.95*baseline+.05*reward.mean()\n            pace.save("actor",seed,ep,sl.stop,p,o,rng,baseline)')
sub('    errors=check()',"""    assert dev=='cuda'
    pace.begin()
    errors=check()
    pace.end()""")
sub("            torch.cuda.synchronize()\n            info=", "            torch.cuda.synchronize()\n            pace.context=None\n            info=")
sub("checks=errors,trainer_sha=", "duty_active_s=pace.active,duty_sleep_s=pace.sleep,checks=errors,trainer_sha=")
sub("if __name__=='__main__':main()", """if __name__=='__main__':
    try:main()
    except BaseException:
        pace.preserve()
        raise""")
write('train_paced.py')
s=(O/'queue_gpu.py').read_text()
sub('import sys,os','from share_guard import cfg\nimport sys,os')
sub("assert read(D/'stage2_receipt.json')['verified']==receipt['verified']","""assert cfg['supersedes_receipt_sha256']==sha(O/'gpu_heads_receipt.json')
assert cfg['verified']==receipt['verified']==read(D/'stage2_receipt.json')['verified']
receipt=cfg""")
a=s.index('    active=smi(');b=s.index('    return None',a)
s=s[:a]+"""    mode=smi('gpu=compute_mode')
    print('preflight',name,util,used,free,mode,flush=True)
    if mode!='Default' or 'L40S' not in name or int(util)>45 or int(used)>2048 or int(free)<32768:
        return (name,util,used,free,mode)
"""+s[b:]
a=s.index('    cmd=[sys.executable');b=s.index("    for seed in receipt['seeds']:",a)
s=s[:a]+"""    env['HEADS_SUPERVISOR']=str(os.getpid())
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
"""+s[b:]
sub("        assert not (O/'admitted.json').exists()", """        assert not (O/'admitted.json').exists()
        assert not any(O.glob('run55*')) and read(O/'state.json')['phase']=='waiting'""")
write('queue_shared.py')
p=O/'gpu_heads_code.zip'
with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ['train_paced.py','share_guard.py','queue_shared.py']:
        z.write(O/name,name)
    z.write(O.parent/'gpu_heads_shared.json','gpu_heads_shared.json')
print(hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_size)
