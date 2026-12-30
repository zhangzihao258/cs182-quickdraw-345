"""Frozen-model feature intervention, exploratory k3 only. Predefined permutation seeds."""
from history_fit import *
PERMS=list(range(18201,18209))
def scramble(tab,seed):
    # One fixed mapping across all times and both ranks. Keep the stroke-specific distribution.
    p=np.random.default_rng(seed).permutation(345)
    return tab.reshape(2,5,345,-1)[:,:,p,:].copy().reshape(tab.shape)
def get(r,geo,ctx,order,bundle):
    nets,tab=bundle
    result={}
    for j in [0]+PERMS:
        other=tab if j==0 else scramble(tab,j)
        x=history_scores(r,geo,ctx,order,({'History':nets['History']},other))
        result[j]=select(x['HistoryMori'],'3')
    return result
def main():
    d,gs=data();a=prepare.verify();geom=make_geom(a,2)
    tic=time.perf_counter();frozen_q={}
    for seed in SEEDS:
        clf,_=frozen(seed);bundle=restore_hist(seed)
        r=make(d,gs,'cal',clf,geom);ctx,order=meta_for(r,d,gs['cal'],clf)
        scores_=get(r,geom[1],ctx,order,bundle)
        target=mean(r,fixed(r,'3'))
        frozen_q[seed]={}
        for j,z in scores_.items():
            q=calibrate(r,z,'3')
            frozen_q[seed][j]=dict(threshold=q,cal_mean=mean(r,first(r,z,q)),target=target)
        assert frozen_q[seed][0]==read(H/f'freeze{seed}.json')['thresholds']['3']['HistoryMori']
        print('cal',seed,round(time.perf_counter()-tic,1),flush=True)
    dumpx('history/scramble_cal.json',frozen_q)
    geom=make_geom(a,3);rows=[]
    for seed in SEEDS:
        clf,_=frozen(seed);bundle=restore_hist(seed)
        r=make(d,gs,'eval',clf,geom);ctx,order=meta_for(r,d,gs['eval'],clf)
        scores_=get(r,geom[1],ctx,order,bundle)
        fmean=mean(r,fixed(r,'3'))
        for j,z in scores_.items():
            meta=frozen_q[seed][j]
            at=first(r,z,meta['threshold']);m=mean(r,at)
            if j==0:
                with np.load(H/f'private{seed}.npz') as prior:np.testing.assert_array_equal(at-r['start']+1,prior['3_HistoryMori'])
                original=m
            ok=(r['pred'][at]==r['y'])
            aligned=max(abs(meta['cal_mean']-meta['target']),abs(m-meta['target']),abs(m-fmean),abs(m-original))<=.01
            rows.append(dict(seed=seed,permutation=j,mean=m,mean_minus_original=m-original,
                acc_pct=ok.mean()*100,early_wrong_pct=((~ok)&(at<r['end'])).mean()*100,strict_vs_original=aligned,**meta))
        print(seed,round(time.perf_counter()-tic,2),flush=True)
        n=[v for v in rows if v['seed']==seed and v['permutation']]
        print('perm accuracy',np.mean([v['acc_pct'] for v in n]),'mean steps',np.mean([v['mean'] for v in n]),'aligned',sum(v['strict_vs_original'] for v in n))
    save('extend/history/scramble.csv',rows)
if __name__=='__main__':main()
