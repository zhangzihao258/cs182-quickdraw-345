"""Recreate cutoff draws from the seed and training counts. No optimization."""
import numpy as np,json,hashlib
from pathlib import Path
from study.fast_eval import write
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
D=Path('runs/confidence_cal')
def main():
    names=['transformer','gru','resnet18','densenet','convnext','vit']
    splits={}
    for part,k in [('train',1400),('val',300),('test',300)]:
        counts=[];ids=[]
        for i in range(345):
            with np.load(f'fastdata/{part}/{i:03}.npz') as z:
                counts.append(z['n']);ids.append(z['ids']);assert len(z['ids'])==k
        splits[part]=(np.concatenate(counts).astype('int64'),np.concatenate(ids))
    assert len(np.unique(np.concatenate([v[1] for v in splits.values()])))==690000
    n=splits['train'][0];seeds=[]
    models={}
    for name in names:
        records=[];args=[]
        for p in [Path('long50/base16')/name,Path('long50/runs')/name]:
            records.extend([json.loads(r) for r in (p/'history.jsonl').read_text().splitlines() if r])
            args.append(read(p/'frozen.json')['args'])
        assert [r['epoch'] for r in records]==list(range(1,51))
        assert all(r['train_n']==len(n) for r in records)
        for a in args:
            assert a['seed']==42 and a['limit']==0 and not a['order']
        assert args[1]['extend_from']=='base16/'+name
        models[name]=dict(args=args,records=records)
    stats=[]
    for ep in range(1,51):
        rng=np.random.default_rng(42+ep)
        rows=rng.permutation(len(n));last=n[rows]
        full=rng.random(len(rows))<.4
        t=np.where(full,last,1+(rng.random(len(rows))*last).astype('int64'))
        stats.append(dict(epoch=ep,assigned_full=int(full.sum()),random_full=int((~full&(t==last)).sum()),
             full=int((t==last).sum()),partial=int((t<last).sum()),one=int((t==1).sum()),two=int((t==2).sum()),three=int((t==3).sum()),
             hash=hashlib.sha256(rows.tobytes()+t.tobytes()).hexdigest()))
    total={key:sum(u[key] for u in stats) for key in list(stats[0])[1:-1]}
    with np.load(D/'validation.npz') as z:
        order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
        assert np.array_equal(splits['val'][1][order[:,230:].ravel()],z['ids'])
        assert splits['val'][0][order[:,:150].ravel()].sum()==255861
    info=dict(models=models,totals=total,epochs=stats,code={k:sha(k) for k in ['study/fast_train.py','long50/study/fast_train.py','long50/study/seq_fast.py','study/stack30.py','study/vote48.py','study/clock41b.py']},numpy=np.__version__,unique=690000)
    write(info,D/'sampling.json');print(total)
if __name__=='__main__':main()