"""Do the same prefix-disagreement controls transfer to the stronger system?
Freeze the stop head. Cross readouts and decision times without test tuning."""
from audit32 import O,read,digest,put,interval,np
from benefit49 import split
from pathlib import Path
import sys,time,json
D=O/'transfer50';SEEDS=[42,73,91]
ARMS=['original','last','25','39','history','reverse','once','flip']
def inputs(tag):
    f=read(O/'roll43/frozen.json');g=read(D/'export.json')
    assert g['ref']==digest(O/'roll43/frozen.json') and g['code']==digest(Path(__file__).with_name('transfer50_export.py'))
    p=O/'vote48'/(tag+'.npz')
    assert digest(p)==read(p.parent/('frozen.json' if tag=='cal' else 'results.json'))['digest']
    z=dict(np.load(p));r=dict(np.load(O/'roll43'/(tag+'.npz')));a=dict(np.load(O/'eof47'/(tag+'_audit.npz')))
    for k in ['n','ids','y']:assert np.array_equal(r[k],z[k]) and np.array_equal(z[k],a[k])
    assert np.array_equal(r['new'],z['old'])
    n=z['n'];s=n.cumsum()-n;end=s+n-1;idx=np.arange(n.sum());prev=idx-1;prev[s]=s
    d=dict(z=z,a=a,s=s,n=n,end=end,idx=idx,y=z['y'],scores=dict(np.load(D/(tag+'.npz'))))
    old=z['old'];d['masks']={k:old!=z['base'+k][:,0] for k in ['25','39']}
    d['masks'].update(last=old!=old[prev],history=old!=z['history'][:,0],flip=(old!=old[prev])&(z['base39'][:,0]==old[prev]))
    d['masks']['once']=d['masks']['reverse']=d['masks']['39']
    d['masks']['original']=np.zeros(len(old),bool)
    d['thresholds']=[f['settings'][f'future_{seed}_3'] for seed in SEEDS]
    return d
def rule(d,name,i,q):
    diff=d['masks'][name];score=d['scores'][str(SEEDS[i])]
    ready=score>=(float(q)+(0. if name=='once' else (-.02 if name=='reverse' else .02))*diff)
    hit=ready.copy();hit[d['end']]=True
    j=np.minimum.reduceat(np.where(hit,d['idx'],len(hit)),d['s'])
    ask=~ready[j]
    if name=='once':
        extra=diff[j]&ready[j]
        ask|=extra&(j==d['end'])
        j=np.minimum(j+extra,d['end'])
    assert (j[ask]==d['end'][ask]).all()
    return j-d['s']+1,ask
def fit(d,mask):
    cfg={'original':d['thresholds']}
    for name in ARMS[1:]:
        cfg[name]=[]
        for i in range(3):
            target=rule(d,'original',i,cfg['original'][i])[0][mask].sum()
            lo=-1.2;hi=1.2;best=(1e9,0.)
            for _ in range(28):
                q=(lo+hi)/2;total=rule(d,name,i,q)[0][mask].sum()
                best=min(best,(abs(int(total-target)),q))
                if total<target:lo=q
                else:hi=q
            assert best[0]<5
            cfg[name].append(best[1])
    return cfg
def compute(d,cfg,mask):
    out=dict(ids=d['z']['ids'],hold=mask);info={};acc={}
    for name in ARMS:
        u=[rule(d,name,i,cfg[name][i]) for i in range(3)]
        t=np.stack([x[0] for x in u],1);ask=np.stack([x[1] for x in u],1)
        if name=='original':
            assert np.array_equal(t,d['a']['future_3_t']) and np.array_equal(ask,d['a']['future_3_ask'])
        j=d['s'][:,None]+t-1;z=d['z'];original=z['old'][j];new=z['base39'][:,0][j]
        plus=np.where(ask,d['a']['expert'][:,None],original)
        if name=='original':assert np.array_equal(plus,d['a']['future_3_out'])
        out[name]=t.astype('int16');out[name+'_ask']=ask
        a=dict(cost=float(t[mask].mean()),asked=float(ask[mask].mean()))
        acc[name]={}
        for key,v in [('old',original),('new',new),('plus',plus)]:
            correct=(v==d['y'][:,None])[mask]
            acc[name][key]=correct.mean(1)
            a[key]=float(correct.mean())
        info[name]=a
    return out,info,acc
def main():
    start=time.time();cal='--val' in sys.argv;tag='cal' if cal else 'test'
    code=digest(Path(__file__))
    if cal:assert not (D/'frozen.json').exists()
    else:
        f=read(D/'frozen.json')
        assert code==f['code'] and not (D/'results.json').exists()
    d=inputs(tag)
    if cal:
        train=split(d['y']);mask=~train;cfg=fit(d,train)
    else:
        cfg=f['params'];mask=np.ones(len(d['n']),bool)
        assert not np.intersect1d(d['z']['ids'],np.load(D/'cal_trace.npz')['ids']).size
    out,stats,_=compute(d,cfg,mask)
    if cal:
        allowed=[k for k in ARMS if abs(stats[k]['cost']-stats['original']['cost'])<=.003]
        choice=max(allowed,key=lambda k:stats[k]['old'])
    else:choice=f['choice']
    path=D/(tag+'_trace.npz');np.savez_compressed(path,**out)
    info=dict(stats=stats,code=code,choice=choice,params=cfg,seconds=time.time()-start,sha=digest(path),source=digest(D/(tag+'.npz')))
    if not cal:info['frozen']=digest(D/'frozen.json')
    put(D/('frozen.json' if cal else 'results.json'),json.dumps(info,indent=2))
    print(choice)
    for k,a in stats.items():print(k,*[round(x,6) for x in a.values()])
def report():
    f=read(D/'frozen.json');r=read(D/'results.json')
    assert digest(D/'frozen.json')==r['frozen'] and r['code']==f['code']==digest(Path(__file__))
    for tag,rec in [('cal',f),('test',r)]:
        data=inputs(tag);path=D/(tag+'_trace.npz')
        assert digest(path)==rec['sha'] and rec['source']==digest(D/(tag+'.npz'))
        mask=~split(data['y']) if tag=='cal' else np.ones(len(data['n']),bool)
        out,info,acc=compute(data,f['params'],mask)
        assert info==rec['stats']
        with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in out.items())
    L=['# 强分类器上，分歧时值得多等吗？','',
        '原策略按 25 路的等待价值决定何时交卷。只改交卷分数，冻结模型权重。每类 35 张对齐原策略的三笔档实际开销，另 35 张验证，平均笔数偏离超过 0.003 的候选不参与选择，按原答案准确率选定 '+f['choice']+'。上游已用过此验证集，属于探索。所有测试图都保留，三个等待模型种子先在原画内平均。',
        '',
        'last 在改判时延后。25、39、history 分别以重排的 25 路、39 路以及带上笔信息的 39 路是否反对原结论为准。flip 要求原答案刚改变且 39 路支持上笔。上述条件成立时分数减 0.02。reverse 同样使用 39 路分歧，反向加 0.02。once 在分歧时只续看一笔并必须提交。所有候选各自重新校准门槛。',
        '',
        '后两列仅用于拆分。换 39 路答案时交卷时刻不变。末列只在请求下一笔落空后，改用含通用图像预训练的完整图 plus，其他情况仍用原 25 路。39 路分歧和替换答案需要额外模型，平均笔数不衡量推理耗时。',
        '',
        '方法|验证 %|测试 %|平均笔数|较原策略差（点）|落空 %|只换 39 路答案 %|落空换 plus %','---|---|---|---|---|---|---|---']
    for key,a in info.items():
        L.append(f"{key}|{100*f['stats'][key]['old']:.3f}|{100*a['old']:.4f}|{a['cost']:.5f}|{interval(acc[key]['old'],acc['original']['old'])}|{100*a['asked']:.3f}|{100*a['new']:.3f}|{100*a['plus']:.3f}")
    L+=['',f"差值为原画配对的近似 95% 区间，未作多重校正。原 25 路固定三笔 67.8097%（2.56618 笔），画完 83.2531%（4.94301 笔）。缓存分数提取 {read(D/'export.json')['seconds']:.2f} 秒、校准验证 {f['seconds']:.2f} 秒、测试 {r['seconds']:.2f} 秒，未计上游模型推理。",'']
    put(O/'round50'/'强组合分歧对照.md','\n'.join(L));print('\n'.join(L[-10:]))
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:main()
