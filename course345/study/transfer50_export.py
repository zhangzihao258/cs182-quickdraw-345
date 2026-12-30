"""CPU export of existing visible 25-branch rollout scores."""
from study import roll43 as p
from study.roll43 import Path,read,write,sha,np,torch,SEEDS,K,stop,time,value
D=Path('runs/transfer50');D.mkdir(exist_ok=True)
@torch.no_grad()
def go(tag):
    f=read(p.D/'frozen.json');assert sha(p.D/'model.pt')==f['sha']
    nets=p.reload_models();ids,r,new,_,x=p.load(tag)
    out={}
    with np.load(p.D/(tag+'.npz')) as ref:
        assert all(np.array_equal(ref[k],v) for k,v in zip(['ids','n','y','new'],[ids,r.n,r.y,new]))
        for seed in SEEDS:
            s=-value(nets['future'][seed],x)
            out[str(seed)]=s
            for k in K:
                key=f'future_{seed}_{k}';q=f['settings'][key]
                assert np.array_equal(stop(r,s,q)-r.start+1,ref[key])
    np.savez_compressed(D/(tag+'.npz'),**out)
    print(tag,len(ids),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);start=time.time()
    for tag in ('cal','test'):go(tag)
    write(dict(code=sha(Path(__file__)),seconds=time.time()-start,ref=sha(p.D/'frozen.json')),D/'export.json')
