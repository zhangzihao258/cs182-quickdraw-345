"""Absolute-confidence evaluation on course345. Never fit on test or rescale the
threshold to a stroke budget. Run from course345 with python study/fixed_confidence.py.
Only already-computed causal predictions are required. NumPy is the sole dependency."""
from pathlib import Path
import numpy as np
import argparse,csv,json,hashlib

O=Path(__file__).resolve().parents[1]/'outputs'
DEFAULTS=(.50,.60,.70,.80,.85,.90,.95)
MAIN='committee25'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def savecsv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def stop(n,confidence,threshold):
    """Return flattened stop indices and natural crossings, including on the last lift."""
    n=np.asarray(n,dtype=np.int64);p=np.asarray(confidence)
    if n.ndim!=1 or not len(n) or np.any(n<1) or p.shape!=(int(n.sum()),):raise ValueError('Invalid lengths')
    if not 0<=threshold<=1 or not np.all((p>=0)&(p<=1)):raise ValueError('Invalid probability')
    end=n.cumsum()-1;start=end+1-n
    hit=p>=threshold
    index=np.minimum(np.minimum.reduceat(np.where(hit,np.arange(len(p)),len(p)),start),end)
    return index,hit[index]

def evaluate(n,y,label,conf,q):
    j,cross=stop(n,conf,q);start=n.cumsum()-n;t=j-start+1
    hit=label[j]==y;early=t<n;last=cross&~early;fallback=~cross
    assert (t>=1).all() and (t<=n).all() and not (early&fallback).any()
    assert (conf[j][cross]>=q).all() and (conf[j][fallback]<q).all()
    acc=lambda mask:float(hit[mask].mean()) if mask.any() else None
    tm=lambda mask:float(t[mask].mean()) if mask.any() else None
    r=dict(threshold=q,drawings=len(n),correct=int(hit.sum()),accuracy=float(hit.mean()),
           mean_strokes=float(t.mean()),median_strokes=float(np.median(t)),p90_strokes=float(np.percentile(t,90)),
           mean_saved=float((n-t).mean()),cross_rate=float(cross.mean()),cross_accuracy=acc(cross),
           cross_mean_strokes=tm(cross),cross_mean_confidence=float(conf[j][cross].mean()) if cross.any() else None,
           early_rate=float(early.mean()),early_accuracy=acc(early),early_mean_strokes=tm(early),
           early_correct_all=float((early&hit).mean()),early_wrong_all=float((early&~hit).mean()),
           last_cross_rate=float(last.mean()),last_cross_accuracy=acc(last),
           fallback_rate=float(fallback.mean()),fallback_accuracy=acc(fallback),fallback_mean_strokes=tm(fallback),
           cross_correct_by3_all=float(((t<=3)&hit&cross).mean()),full_accuracy=float((label[start+n-1]==y).mean()))
    return r,t,hit,cross,j

def load_predictions(root,manifest):
    def data(rel):
        path=root/rel/'test.npz'
        manifest[rel]=sha(path)
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in ['ids','n','y','top','prob']}
    rank=data('mgroup32')
    def align(z):
        for key in ['ids','n','y']:assert np.array_equal(rank[key],z[key]),key
    def member(rel):
        z=data(rel);align(z)
        assert z['top'].shape==z['prob'].shape==(int(z['n'].sum()),5)
        assert (np.diff(z['prob'],axis=1)<=0).all()
        return z
    cfg=read(root/'mgroup32'/'frozen.json')['models']
    assert len(cfg)==25 and cfg[:3]==['runs/aug29/geometry','long50/runs/resnet18','long50/runs/vit']
    geo=member('aug29/geometry');cnn=member('l40s_128_long/resnet18');vit=member('l40s_128_long/vit')
    sizes=rank['n'];rows=int(sizes.sum())
    assert len(sizes)==103500 and rows==511602 and len(np.unique(rank['ids']))==len(sizes)
    assert np.all(np.bincount(rank['y'],minlength=345)==300)
    def simple(name,z):
        return name,z['top'][:,0].copy(),z['prob'][:,0].copy()
    # Exactly the score from study.clock41b.design, retaining the classifier's original tie rule.
    winner=np.empty(rows,np.int16);conf=np.empty(rows,'f')
    for lo in range(0,rows,2048):
        sl=slice(lo,lo+2048);a=rank['top'][sl];r=np.arange(len(a))
        v=np.zeros((len(a),345),'f');v[r[:,None],a]=rank['prob'][sl]
        extra=np.zeros((len(a),3,345),'f')
        for i,x in enumerate([geo,cnn,vit]):extra[r[:,None],i,x['top'][sl]]=x['prob'][sl]
        v+=.5*extra.mean(1)
        mx=v.max(1);winner[sl]=np.where(v[r,a[:,0]]==mx,a[:,0],v.argmax(1))
        conf[sl]=mx/1.5
    rp=root/'roll43/test.npz';manifest['roll43']=sha(rp)
    assert manifest['roll43']==read(rp.parent/'results.json')['files']['test.npz']
    with np.load(rp) as ref:
        align(ref);assert np.array_equal(winner,ref['new'])
    yield MAIN,winner,conf
    path=root/'vote48/test.npz';manifest['vote48']=sha(path)
    assert manifest['vote48']==read(path.parent/'results.json')['digest']
    with np.load(path) as z:
        align(z);assert np.array_equal(winner,z['old'])
        yield 'committee39',z['base39'][:,0].copy(),z['base39_p'][:,0].copy()
    for key in ['iid','grouped']:
        point=member('path45/'+key)
        a=np.empty(rows,np.int16);b=np.empty(rows,'f')
        for lo in range(0,rows,2048):
            sl=slice(lo,lo+2048);ix=np.arange(len(a[sl]))[:,None]
            total=np.zeros((len(ix),345),'f')
            total[ix,point['top'][sl]]=75*point['prob'][sl]
            total[ix,cnn['top'][sl]]+=25*cnn['prob'][sl]
            a[sl]=total.argmax(1);b[sl]=total.max(1)/100
        path=root/'path46'/(key+'_test.npz');manifest['path46/'+key]=sha(path)
        assert manifest['path46/'+key]==read(path.parent/(key+'_checked.json'))['files'][path.name]
        with np.load(path) as ref:
            align(ref);assert np.array_equal(a,ref['latest'])
        yield 'pair_'+key,a,b
        yield simple('point_'+key,point)
    yield simple('geometry',geo)
    yield simple('resnet18',cnn)
    yield simple('vit',vit)
    for k in ('densenet','convnext','gru','transformer'):
        yield simple(k,member('l40s_128_long/'+k))

def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def num(x):return '—' if x is None else f'{x:.3f}'
names=dict(committee25='25 路原组合',committee39='39 路重排组合',pair_iid='坐标＋图像（随机位移）',pair_grouped='坐标＋图像（方向聚集）',
           point_iid='坐标 Transformer（随机位移）',point_grouped='坐标 Transformer（方向聚集）',
           geometry='坐标 Transformer（几何增强）',resnet18='ResNet-18',vit='ViT',densenet='DenseNet',convnext='ConvNeXt',gru='坐标 GRU',transformer='坐标 Transformer')
def report(folder,rows,hist,primary):
    ref=[x for x in rows if x['model']==MAIN]
    focus=[x for x in rows if x['threshold']==primary]
    a=next(x for x in ref if x['threshold']==primary)
    lines=['# 第一次达到指定置信度时交卷','',
        f"345 类课程集，103,500 张测试画，每类 300 张。主表使用 {pct(primary)}，所有模型共用同一阈值。每张画独立作答，首次达到就交卷，不要求连着两笔达标。若一直未达到，则用最后一笔的预测。下面的总体准确率包含所有画。", '',
        f"原 25 路组合平均看 {a['mean_strokes']:.3f} 笔，答对 {a['correct']:,} 张，总体准确率 {pct(a['accuracy'])}。看完所有笔画时的准确率为 {pct(a['full_accuracy'])}。", '',
        '## 同一个识别器，改变交卷门槛','',
        '门槛|平均笔数|总体准确率|达标占比|达标时平均笔数|达标准确率|提前且答对占全部|未达标占比|未达标准确率',
        '---|---|---|---|---|---|---|---|---']
    for x in ref:
        lines.append('|'.join([pct(x['threshold']),num(x['mean_strokes']),pct(x['accuracy']),pct(x['cross_rate']),num(x['cross_mean_strokes']),pct(x['cross_accuracy']),pct(x['early_correct_all']),pct(x['fallback_rate']),pct(x['fallback_accuracy'])]))
    lines+=['','## 在同一个门槛下比较识别器','',
        '模型|平均笔数|总体准确率|达标占比|达标准确率|画完前停止占比|提前停止时准确率|提前且答对占全部|前三笔内达标且答对占全部|完整图准确率',
        '---|---|---|---|---|---|---|---|---|---']
    for x in focus:
        lines.append('|'.join([names[x['model']],num(x['mean_strokes'])]+[pct(x[k]) for k in ('accuracy','cross_rate','cross_accuracy','early_rate','early_accuracy','early_correct_all','cross_correct_by3_all','full_accuracy')]))
    lines+=['','## 原 25 路组合在第几笔作答','',
        '每行按实际观察笔数分组，含末笔交卷。达标准确率只计算首次达标的画。','',
        '笔数|全部交卷数|占全部|该组准确率|首次达标数|达标准确率|未达标画完数','---|---|---|---|---|---|---']
    for x in hist:
        if x['model']==MAIN and x['threshold']==primary:
            lines.append('|'.join([str(x['stroke']),str(x['stops']),pct(x['share']),pct(x['accuracy']),str(x['crossings']),pct(x['cross_accuracy']),str(x['fallbacks'])]))
    lines+=['','## 如何读这些数字','',
       '- 每张画的作答只计一次，用停止时得分最高的类别和真类对比。平均笔数按原画计算，不对批次平均值再作平均。',
       '- 提前停止要求停止笔数严格小于画的总笔数。达标包括恰在末笔首次达标。未达标即末笔也没有达到门槛。三组互斥划分为画完前达标、末笔才达标、画完仍未达标。',
       '- 提前且答对占全部 = 画完前就达标并答对的张数 ÷ 103,500。前三笔内达标且答对也按全部画计算，包含短图末笔达标。两项都不会因为排除低分图片而抬高成绩。',
       '- 25 路沿用原逐笔组合。先用 25 路重排得分，再与其中坐标几何增强、ResNet-18、ViT 的均分按 2∶1 混合。39 路按候选类别重新评分。两路组合按坐标 75% 和图像 25% 加权。原模型只缓存前五名时，未列出的概率当作零，不把前五名重新归一化。已逐笔核对 25 路和两路组合的类别与旧评测一致。',
       '- 分数沿用各模型自己的输出，候选范围和分数校准不同。80% 门槛不保证答对率恰好为 80%。对比模型时，同时看达标占比、实际准确率和提前且答对比例。完整图专用模型没有逐笔预测，不参与此表。',
       '- 上一版固定笔数和同平均笔数的等待策略仍可作补充对照。新表不根据测试集重新选择阈值。','',
       '[所有指标](metrics.csv) · [每笔分布](by_stroke.csv) · [输入校验清单](manifest.json) · [评测脚本](../../study/fixed_confidence.py)','']
    (folder/'固定置信度评测.md').write_text('\n'.join(lines),encoding='utf8')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=float,default=.8)
    parser.add_argument('--thresholds',type=float,nargs='+',default=DEFAULTS)
    parser.add_argument('--output',type=Path,default=O/'fixed_confidence')
    args=parser.parse_args()
    qs=sorted(set([*args.thresholds,args.primary]))
    if not all(0<=q<=1 for q in qs):parser.error('Thresholds must be in [0,1]')
    folder=args.output;folder.mkdir(exist_ok=True,parents=True)
    with np.load(O/'mgroup32/test.npz') as z:ids,n,y=z['ids'],z['n'].astype('int64'),z['y']
    rows=[];hist=[];manifest={}
    traces=dict(ids=ids,n=n,y=y)
    for name,label,conf in load_predictions(O,manifest):
        assert label.shape==conf.shape==(n.sum(),) and np.all((label>=0)&(label<345))
        for q in qs:
            a,t,hit,cross,j=evaluate(n,y,label,conf,q)
            rows.append(dict(model=name,**a))
            if q==args.primary:
                traces[name+'_stop']=t.astype('int16');traces[name+'_label']=label[j]
                traces[name+'_confidence']=conf[j];traces[name+'_cross']=cross
                print(name,a['correct'],num(a['mean_strokes']),pct(a['accuracy']),pct(a['early_correct_all']),flush=True)
            bins=np.minimum(t,11)
            count=lambda b:np.bincount(bins[b],minlength=12)
            h=count(t>=1);r=count(hit);c=count(cross);v=count(cross&hit)
            assert h.sum()==len(n) and r.sum()==a['correct']
            for k in range(1,12):
                hist.append(dict(model=name,threshold=q,stroke=k if k<11 else '11+',stops=int(h[k]),share=h[k]/len(n),
                    accuracy=r[k]/h[k] if h[k] else None,crossings=int(c[k]),cross_accuracy=v[k]/c[k] if c[k] else None,
                    fallbacks=int(h[k]-c[k]),correct=int(r[k]),cross_correct=int(v[k])))
    np.savez_compressed(folder/'primary_traces.npz',**traces)
    savecsv(folder/'metrics.csv',rows);savecsv(folder/'by_stroke.csv',hist)
    meta=dict(primary=args.primary,thresholds=qs,drawings=len(n),prefixes=int(n.sum()),source_sha256=manifest,
              script_sha256=sha(Path(__file__)),trace_sha256=sha(folder/'primary_traces.npz'))
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    report(folder,rows,hist,args.primary)
if __name__=='__main__':main()
