"""Evaluate completed single/multi pairs only. No retraining or selection on evaluation cases."""
from progressive import *
from evaluate import stats
@torch.no_grad()
def replay_net(d,ix,tensors_,net):
    z,v,y=tensors_
    n=d['n'][ix].astype(int);end=n.cumsum()-1;start=end-n+1
    off=(d['n'].cumsum()-d['n'])[ix]
    pred=np.zeros(n.sum(),int)
    conf=np.zeros(n.sum(),'f');mori=np.zeros(n.sum(),'d')
    for r,ln in jobs(n,None):
        a,b=mini(z,v,off,r,ln)
        h,states=net(a,b)
        top=h.softmax(-1).topk(2)
        dst=start[r,None]+np.arange(ln)
        pred[dst]=h.argmax(-1).numpy()
        conf[dst]=top.values[:,:,0].numpy()
        gap=(top.values[:,:,0]-top.values[:,:,1]).numpy()
        mori[dst]=gap+np.arange(ln)*.25
    return dict(n=n,start=start,end=end,pred=pred,y=d['y'][ix],ids=d['ids'][ix],confidence=conf,mori=mori)
def load_model(tag):
    meta=read(V/(tag+'.json'))
    path=V/(tag+'.pt')
    assert sha(path)==meta['sha'] and meta['suffix99']==0 and meta['source']==sha(V.parent/'progressive.py')
    net=Progressive(tag.startswith('multi'))
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()
def variants(r):
    return dict(Confidence=r['confidence'],Mori=r['mori'])
def eval_pair(seed,d,gs,t):
    rows=[];paired=[];preds={};freeze={};private={}
    for mode in ['multi','single']:
        tag=mode+str(seed);net=load_model(tag)
        r=replay_net(d,gs['cal'],t,net);freeze[mode]={}
        for k in BUDGETS:
            freeze[mode][k]={}
            for policy,s in variants(r).items():
                q=.8 if k=='tau80' and policy=='Confidence' else calibrate(r,s,k)
                freeze[mode][k][policy]=dict(threshold=q,target=mean(r,fixed(r,k)),cal_mean=mean(r,first(r,s,q)))
    dump(f'progressive/freeze_{seed}.json',freeze)
    for mode in ['multi','single']:
        tag=mode+str(seed);net=load_model(tag)
        r=replay_net(d,gs['eval'],t,net)
        with np.load(D/f'run{seed}'/'trn'/'predictions_private.npz') as ar:
            np.testing.assert_array_equal(ar['ids'],r['ids']);np.testing.assert_array_equal(ar['y'],r['y'])
        preds[mode]={}
        def save_at(k,policy,at,score=None,meta={}):
            row=stats(seed,k,policy,r,at,score,meta)
            rows.append(dict(model=mode,**row))
            private[f'{mode}_{k}_{policy}_step']=(at-r['start']+1).astype('i2')
            private[f'{mode}_{k}_{policy}_class']=r['pred'][at].astype('i2')
            if policy=='fixed':preds[mode][k]=r['pred'][at]
        for k in ('1','2','3','5','full'):
            save_at(k,'fixed',r['end'] if k=='full' else fixed(r,k))
        for k in BUDGETS:
            for policy,s in variants(r).items():
                meta=freeze[mode][k][policy]
                save_at(k,policy,first(r,s,meta['threshold']),s,meta)
    for k,v in preds['multi'].items():
        z=tr.pair(v,preds['single'][k],r['y'],seed)
        paired.append(dict(seed=seed,budget=k,comparison='multi-single',wins=z['wins'],losses=z['losses'],
                      delta_pp=z['delta_pp'],ci_low=z['ci95_pp'][0],ci_high=z['ci95_pp'][1]))
    np.savez_compressed(V/f'private{seed}.npz',**private)
    save(f'progressive/metrics{seed}.csv',rows)
    save(f'progressive/pairs{seed}.csv',paired)
    print('paired',seed,[(p['budget'],round(p['delta_pp'],3)) for p in paired])
def collect():
    rows=[];comparisons=[]
    for seed in SEEDS:
        p=V/f'metrics{seed}.csv'
        if not p.is_file():continue
        for f,arr in [(p,rows),(V/f'pairs{seed}.csv',comparisons)]:
            with f.open(encoding='utf-8-sig') as stream:arr.extend(csv.DictReader(stream))
    assert len(rows)>0
    result=[]
    for name,k,met in dict.fromkeys((x['model'],x['budget'],x['method']) for x in rows):
        sub=[x for x in rows if (x['model'],x['budget'],x['method'])==(name,k,met)]
        result.append(dict(model=name,budget=k,method=met,seeds=len(sub),**{key:float(np.mean([float(row[key]) for row in sub]))
           for key in ['mean','acc_pct','early_pct','early_correct_pct','early_wrong_pct']}))
    save('progressive/summary.csv',result);save('progressive/pairs.csv',comparisons)
    for row in result:
        if row['method']=='fixed' or row['budget']=='tau80':
            print(row['model'],row['budget'],row['method'],round(row['mean'],4),round(row['acc_pct'],3))
if __name__=='__main__':
    done=[s for s in SEEDS if (V/f'single{s}.json').exists() and not (V/f'metrics{s}.csv').exists()]
    if done:
        d,g=data();t=tensors(d)
        for s in done:eval_pair(s,d,g,t)
    if (V/'metrics5511.csv').exists():collect()
