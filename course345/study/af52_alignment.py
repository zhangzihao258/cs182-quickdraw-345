"""One-time correction after checking gray128 projection, before any epoch.
Re-use only checkpoints that never invoke planes(). Preserve original copies.
"""
from study.af52_train import *
import shutil,fcntl
def real_cache():
    for split in ['train','val']:
        z=np.load(DATA/split/'000.npz')
        raw=np.memmap(DATA/(split+'.gray128'),mode='r',dtype=np.uint8).reshape(-1,128,128)
        b=np.r_[0,z['sizes'].cumsum()];ix=0;new=[];old=[]
        for count in z['n'][:80]:
            begin=b[ix]
            for j in range(int(count)):
                a=z['xy'][begin:b[ix+1]].astype(float)
                h=a.max(0);lo=a.min(0);f=(2*a-h-lo)/max(1.,max(h-lo))
                for k,values in [(56,new),(60,old)]:
                    x,y=np.rint(f*k+63.5).astype(int).T
                    values.extend(raw[ix,y,x]>0)
                ix+=1
        print(split,len(new),np.mean(new),np.mean(old),flush=True)
        assert np.mean(new)>.999 and np.mean(new)>np.mean(old)
if __name__=='__main__':
    real_cache()
    if 'migrate' not in sys.argv:sys.exit()
    lock=(ROOT/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    before=ROOT.parent/'af52_pre_alignment'
    orig=before/'af52_train.py'
    assert sha(orig)=='d7a2fb219b10c56801789f7009aac408b6aadbef251d321111fe0a9d87c7c133'
    assert orig.read_bytes().replace(b'feat[:,:,:2]*60+',b'feat[:,:,:2]*56+')==Path('study/af52_train.py').read_bytes()
    new=code();initial=dict(new,af52_train=sha(orig))
    kept=[];reset=[]
    for m,a in JOBS:
        d=ROOT/m/a;archive=before/m/a
        if not d.exists():continue
        if m=='resnet18' and a.startswith('B_'):
            assert not archive.exists()
            archive.parent.mkdir(exist_ok=True,parents=True)
            d.rename(archive);reset.append((m,a));continue
        spec=read(d/'config.json');assert spec['code']==initial
        x=torch.load(d/'state.pt',weights_only=True,map_location='cpu')
        assert x['spec']==spec and not x['history'] and x['partial']['seen']==12*BS
        shutil.copytree(d,archive)
        x['spec']['code']=new
        save(x,d/'state.pt');write(x['spec'],d/'config.json');kept.append((m,a))
    assert len(kept)==16
    write(dict(before=initial,after=new,retained=kept,discarded=reset,change='only planes scale 60 -> 56; retained jobs never call planes'),ROOT/'alignment.json')
    print('kept',len(kept),'reset',reset)