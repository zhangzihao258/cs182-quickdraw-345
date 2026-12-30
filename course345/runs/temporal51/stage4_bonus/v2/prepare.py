"""Run from course345. Validate the historical split and gray128 replay."""
from pathlib import Path
import sys, csv, hashlib, json, time
import numpy as np
import torch, cv2
sys.path.insert(0,str(Path.cwd()))
from study.temporal51_bonus4 import roles
from study.temporal51_bonus4_export import sha,weights
from study.vision_fast import build_image
from study.drift32_vision import rasterize_128
D=Path(__file__).resolve().parent
T=D.parents[1]
S=T/'stage3_stop'
B=T/'stage2_baseline/data'
W=T/'augmentation/v2/transfer/base.pt'
HASH='ccfbe08317b41b4acd48be4f352b2219405eaded27ca138932b1c89368bc3f0a'
def digest(x): return hashlib.sha256(x).hexdigest()
def read(p): return json.loads(p.read_bytes())
def save(p,x):
    f=D/p
    if f.exists():
        assert read(f)==x, f
    else: f.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def verify():
    m=read(S/'manifest.json')
    b=read(B/'manifest.json')
    assert sha(S/'data.npz')==m['data']
    assert m['archive']==b['archive_sha256'] and m['split']==b['split_sha256']==sha(Path('data/processed/split_ids.json'))
    assert read(B/'labels.json')==m['labels'] and len(set(m['labels']))==345
    assert not b['cross_role_train_val_trajectories']
    assert b['groups']['confirm']['id_sha256']==m['reserved']
    with np.load(S/'data.npz') as f:
        a={k:f[k] for k in f.files}
    ids=a['ids']
    assert len(np.unique(ids))==len(ids)==69000
    for j,name in enumerate(['fit','temperature','calibration','confirmation']):
        q=ids[a['role']==j]
        assert digest(q.astype('<i8').tobytes())==m['roles'][name]['sha256']
    assert set(ids)==set(map(int,(B/'tune.ids').read_text().split()+(B/'cal.ids').read_text().split()))
    assert not set(ids).intersection(map(int,(B/'confirm.ids').read_text().split()))
    ptr=np.r_[0,a['sizes'].cumsum()]
    st=np.r_[0,a['n'].cumsum()]
    assert st[-1]==len(a['sizes']) and ptr[-1]==len(a['xy'])
    a.update(st=st,ptr=ptr)
    groups={}; rows=[]
    for i,key in enumerate(ids):
        l,h=st[i:i+2]
        g=digest(a['sizes'][l:h].astype('<i4').tobytes()+b'|'+a['xy'][ptr[l]:ptr[h]].tobytes())
        role=['fit',None,'cal','eval'][a['role'][i]]
        assert groups.setdefault(g,role)==role
        if role: rows.append([str(key),role,g])
    if not (D/'roles.csv').exists():
        with (D/'roles.csv').open('x',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['id','role','group'])
            writer.writerows(rows)
    with (D/'roles.csv').open(newline='') as f:
        assert list(csv.reader(f))[1:]==rows
    gs=roles(a,D/'roles.csv','both')
    counts={k:len(v) for k,v in gs.items()}
    assert counts==dict(fit=34500,cal=13800,eval=12075)
    with np.load(B/'train.npz') as z:
        assert len(z['key'])==483000 and not np.intersect1d(z['key'],ids).size
        total=int(z['n'].sum())
        assert total==2393367
    save('roles_audit.json',dict(counts=counts,source=sha(S/'manifest.json'),roles_sha256=sha(D/'roles.csv'),
        split=m['split'],labels=b['labels_sha256'],archive=m['archive'],reserved_excluded=34500,temperature_excluded=8625,
        validation_history='Reused stage3 validation roles. No fresh holdout. No model selection.',
        trajectory_groups=len(groups),duplicate_excess=len(ids)-len(groups),train_prefixes=total,val_prefixes=513035))
    print(counts,len(groups),flush=True)
    return a
def drawing(a,i):
    l,h=a['st'][i:i+2]
    p=a['ptr']
    return [a['xy'][p[j]:p[j+1]].astype('f') for j in range(l,h)]
def render(d,t):
    visible=d[:t]
    return rasterize_128(np.concatenate(visible),np.array(list(map(len,visible))))
def net():
    assert sha(W)==HASH
    assert sha(Path('study/vision_fast.py'))=='1ee0779e7915dcf38c0752e43b5d51b2ab189d2d1e526d46413eb3200776e829'
    assert sha(Path('study/fast_train.py'))=='a7eb4df4eca385ddcd392efd1f30ba732bbc9b3f67cd9ff296e09af081ba7e42'
    return weights(build_image('resnet18',128),W).requires_grad_(False).to(memory_format=torch.channels_last)
def inp(pix):
    return (torch.from_numpy(pix).float()/255.)[:,None].expand(-1,2,-1,-1).contiguous(memory_format=torch.channels_last)
@torch.inference_mode()
def bench(a):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model=net()
    rows=np.flatnonzero((a['role']==0)&(a['n']>=3))[:16]
    assert a['rows'][rows].tolist()==[1,8,12,13,18,20,21,24,30,33,36,38,39,41,43,44]
    pix=np.stack([render(drawing(a,i),t) for i in rows for t in (1,2,3)])
    assert digest(pix.tobytes())=='929e2bab1c1c4475bf2b7d2376cb117fa210d5e8c69b20aa64bb1fdad7651504'
    x=inp(pix)
    ref=np.array([173,173,309,173,0,275,293,27,1,228,284,284,173,265,139,177,28,86,173,60,60,173,7,229,60,1,1,263,150,266,173,316,105,279,294,294,60,60,21,60,60,275,150,1,0,7,0,314])
    buf=[]
    lin=model[-1][-1]
    handle=lin.register_forward_pre_hook(lambda module,inputs:buf.append(inputs[0]))
    pred=model(x); z=buf.pop()
    handle.remove()
    assert z.shape==(48,512) and pred.shape==(48,345)
    torch.testing.assert_close(lin(z),pred,rtol=0,atol=0)
    tic=time.perf_counter()
    pred2=model(x)
    sec=time.perf_counter()-tic
    assert torch.equal(pred,pred2)
    print('reference',pred.argmax(1).tolist(),'FPS',48/sec,flush=True)
    agree=int((pred.argmax(1).numpy()==ref).sum())
    print('agreement',agree,flush=True)
    record=dict(backbone=HASH,remote_reference='long50/runs/resnet18/val.npz',reference_sha256='b10b46e2b01f33dca72cce4dcc424db130e2fbb1da73bf309fb8c8f28a53626b',
        reference_precision='GPU BF16',candidate_precision='CPU FP32',sample='16 fit drawings x first three prefixes',
        raster_sha256=digest(pix.tobytes()),pixel_identical=True,linear_max_abs=0.,top1_matches=agree,total=len(ref),seconds=sec,threads=4,
        cpu_prefixes_per_second=48/sec,cpu_forward_hours_est=2906402*sec/48/3600)
    if not (D/'benchmark.json').exists(): save('benchmark.json',record)
if __name__=='__main__':
    assert __debug__
    bench(verify())
