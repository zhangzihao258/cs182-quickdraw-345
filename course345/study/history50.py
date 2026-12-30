"""Check whether the rival has appeared before. One validation choice on the
two-expert setup. No second model-specific selection on the large committee."""
import pace50 as p,transfer50 as big
from audit32 import np,read,O,put,digest,interval
from pathlib import Path
import time,sys,json
D=O/'history50';D.mkdir(exist_ok=True)
keys=('base','different','vote','recent','return','unseen','ever','older')
def evidence(d):
    # Each point at time t can only receive votes from indices t-lag >= 1
    old=d['old'];other=d['other'];pos=d['idx']-np.repeat(d['s'],d['n'])
    dif=old!=other;agree=np.zeros(len(pos),int);rival=np.zeros_like(agree)
    recent=np.zeros_like(dif)
    for lag in range(1,int(pos.max())+1):
        i=np.flatnonzero(pos>=lag)
        agree[i]+=old[i-lag]==old[i]
        rival[i]+=old[i-lag]==other[i]
        if lag==1:recent[i]=old[i-lag]==other[i]
    # vote gives continuous pressure to wait when earlier answers disagree.
    return dict(base=0.,different=dif,vote=(pos-agree)/np.maximum(pos,1),recent=recent&dif,
        **{'return':dif&(rival>0)&(agree==0)},unseen=dif&(rival==0),ever=dif&(rival>0),older=dif&(rival>0)&~recent)
def get(tag,large):
    if large:
        z=big.inputs(tag)
        d=dict(old=z['z']['old'],other=z['z']['base39'][:,0],ids=z['z']['ids'],n=z['n'],s=z['s'],idx=z['idx'],y=z['y'],g=1,
               qs=z['thresholds'],scores=[z['scores'][str(k)] for k in big.SEEDS],ref=z['a']['future_3_t'])
    else:
        r=p.get(tag)
        d=dict(old=r['old'],other=r['current'],ids=r['ids'],n=r['n'],s=r['s'],idx=np.arange(len(r['old'])),y=r['y'],g=r['g'],
               qs=[r['q']],scores=[r['z']],ref=r['3_paired_t'][:,None])
    d['signals']=evidence(d)
    return d
def decision(d,z,q):
    m=z>=q;m[d['s']+d['n']-1]=True
    return np.minimum.reduceat(np.where(m,d['idx'],len(m)),d['s'])-d['s']+1
def fit(d):
    params={}
    for k in keys:
        qs=[]
        for j,a in enumerate(d['scores']):
            z=a-.02*d['signals'][k];goal=d['ref'][:,j].sum()
            if k=='base':q=d['qs'][j]
            else:
                lo=-1.21;hi=1.21;best=(1e9,0.)
                for _ in range(28):
                    mid=(lo+hi)/2;actual=decision(d,z,mid).sum()
                    best=min(best,(abs(int(actual-goal)),mid))
                    if actual<goal:lo=mid
                    else:hi=mid
                assert best[0]<5
                q=best[1]
            qs.append(float(q))
        params[k]=qs
    return params
def compute(d,params):
    out={};metrics={}
    for k in keys:
        t=np.stack([decision(d,a-.02*d['signals'][k],q) for a,q in zip(d['scores'],params[k])],1)
        assert t.shape==d['ref'].shape
        if k=='base':assert np.array_equal(t,d['ref'])
        out[k]=t.astype('int16')
        hit=d['old'][d['s'][:,None]+t-1]==d['y'][:,None]
        v=dict(acc=float(hit.mean()),time=float(t.mean()))
        if d['g']==9:
            u=t.reshape(-1,9);h=hit.reshape(-1,9)
            v.update(robust=float(h.all(1).mean()),cost=float(u[:,1:].mean()),edit=float(h[:,1:].mean()),early=float((~h[:,1:]&(u[:,1:]<u[:,:1])).any(1)[h[:,0]].mean()))
        metrics[k]=v
    return out,metrics
def save(tag,d,cfg):
    out,v=compute(d,cfg);path=D/(tag+'.npz')
    np.savez_compressed(path,ids=d['ids'],**out)
    return dict(stats=v,sha=digest(path))
def main():
    code={k:digest(Path(__file__).with_name(k+'.py')) for k in ['history50','pace50','transfer50']};start=time.time()
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        a=get('calibration',False);b=get('cal',True)
        small=fit(a);large=fit(b)
        c=save('calibration',a,small);v=save('validation',get('validation',False),small)
        z=save('cal',b,large)
        cs=c['stats'];vs=v['stats']
        eligible=[k for k in keys if cs[k]['acc']>=cs['base']['acc']-.001 and vs[k]['early']<=vs['base']['early']+.001 and vs[k]['cost']<=vs['base']['cost']+.01]
        pick=max(eligible,key=lambda k:(vs[k]['robust'],vs[k]['edit'],cs[k]['acc']))
        put(D/'frozen.json',json.dumps(dict(code=code,small=small,large=large,eligible=eligible,pick=pick,seconds=time.time()-start,
            records=dict(calibration=c,validation=v,cal=z),primary='ever vs unseen at matched average cost. Transfer rule chosen on paired validation to 25 without further arm search.'),indent=2))
        print(pick,eligible)
        for k in keys:print(k,round(cs[k]['acc'],5),round(vs[k]['robust'],5),round(vs[k]['early'],5))
    else:
        f=read(D/'frozen.json');assert f['code']==code and not (D/'results.json').exists()
        records={}
        for tag in ['clean','iid','cluster','second','third','test']:
            records[tag]=save(tag,get(tag,tag=='test'),f['large' if tag=='test' else 'small'])
            print(tag,records[tag]['stats'][f['pick']],flush=True)
        put(D/'results.json',json.dumps(dict(records=records,seconds=time.time()-start,frozen=digest(D/'frozen.json')),indent=2))
def report():
    f=read(D/'frozen.json');r=read(D/'results.json');pick=f['pick']
    assert digest(D/'frozen.json')==r['frozen']
    for k,h in f['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    allrows=dict(f['records'],**r['records']);rows=[]
    for tag,rec in allrows.items():
        large=tag in ['cal','test']
        d=get(tag,large);p0=D/(tag+'.npz')
        out,v=compute(d,f['large' if large else 'small'])
        assert digest(p0)==rec['sha'] and v==rec['stats']
        with np.load(p0) as z:
            assert np.array_equal(z['ids'],d['ids']) and all(np.array_equal(u,z[k]) for k,u in out.items())
        if tag in f['records']:continue
        for k,y in [('ever','unseen'),('ever','recent'),(pick,'base'),('vote','base')]:
            if k==y:continue
            def hit(name):return d['old'][d['s'][:,None]+out[name]-1]==d['y'][:,None]
            a,b=hit(k),hit(y)
            if d['g']==1:row=[interval(a.mean(1),b.mean(1)),'—','—']
            else:
                def risk(name,h):
                    t=out[name].reshape(-1,9)
                    return ((~h[:,1:])&(t[:,1:]<t[:,:1])).any(1)
                a=a.reshape(-1,9);b=b.reshape(-1,9);m=a[:,0]&b[:,0]
                row=[interval(a[:,1:].mean(1),b[:,1:].mean(1)),interval(a.all(1),b.all(1)),interval(risk(k,a)[m],risk(y,b)[m])]
            rows.append('|'.join([tag,k+' − '+y]+row))
    L=['# 分歧时，反对票是否来自先前猜过的类别？','',
       '同一套规则分别用于两路模型和更强的 25 路组合。原答案不变。前者的反对票来自当前两路重排，后者来自 39 路组合。每遇到指定条件，交卷分数减 0.02。每个等待模型分别在 24,150 张校准图上对齐原平均笔数。只用两路模型的验证选型，原图最多降 0.1 点、编辑验证提前错最多增加 0.1 点、编辑笔数最多增加 0.01，再选九版全对最高的 '+pick+'。强组合只重定分数门槛，没有再次挑选条件。',
       '',
       'different 只要分歧就延后。vote 按以往猜测中不支持当前答案的比例延后，第一笔无历史时不调整。其余都要求当前发生分歧。recent 要求对手是上笔答案，ever 要求对手曾出现，older 排除上笔，return 要求对手曾出现而当前答案首次出现，unseen 要求对手从未出现。',
       '',
       '规则|两路干净 %|笔数|随机编辑 %|编辑笔数|九版全对 %|提前错 %|强组合干净 %|强组合笔数','---|---|---|---|---|---|---|---|---']
    for k in keys:
        a,b,c=[allrows[tag]['stats'][k] for tag in ['clean','iid','test']]
        L.append(f"{k}|{100*a['acc']:.3f}|{a['time']:.5f}|{100*b['edit']:.3f}|{b['cost']:.5f}|{100*b['robust']:.3f}|{100*b['early']:.3f}|{100*c['acc']:.3f}|{c['time']:.5f}")
    L+=['','左减右，按原画配对的近似 95% 区间，单位为百分点。clean 与 test 分别是两路与强组合的干净图，后者三个种子先按原画平均。iid 与 cluster 为第四组随机及聚集排列，second 和 third 为第二和第三组。九版全对含原画，提前错差只看两种策略原图都答对的画。复用已有测试组，结果为探索。','',
    '组别|方法|原图或编辑准确率差|九版全对差|提前错差','---|---|---|---|---']+rows+['',f"缓存回放，校准验证 {f['seconds']:.1f} 秒、测试 {r['seconds']:.1f} 秒，未计上游推理。",'']
    put(O/'round50'/'反对票来自哪一笔.md','\n'.join(L))
    print('\n'.join(L[9:17]))
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:main()
