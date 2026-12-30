"""Independently recheck all primary crossings, plus compare at fixed evidence."""
from calibrate_confidence import *
from fixed_confidence import savecsv,pct
import csv
def csvrows(k):
    with (D/k).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def interval(v):return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
def main():
    meta=read(D/'results.json');f=read(D/'locked.json')
    assert meta['locked']==sha(D/'locked.json')
    assert all(sha(D/k)==v for k,v in meta['files'].items())
    a=read(D/'sampling.json');s=a['totals']
    assert all(sha(Path(__file__).with_name(Path(path).name))==h for path,h in a['code'].items() if path!='study/fast_train.py')
    assert s['full']+s['partial']==483000*50
    assert s['assigned_full']+s['random_full']==s['full']
    tr=read(O/'vote48/trained.json');cfg=read(O/'mgroup32/frozen.json');ex=read(O/'external47/lock.json')
    assert cfg['models']==tr['sources'][:25] and len(set(tr['sources']))==39 and set(tr['sources'])==set(ex['paths']['clean'])
    assert cfg['split_seed']==3042 and tr['models']['base39']['samples']==255861
    savecsv(D/'sources.csv',[dict(index=i+1,source=k,in_online25=int(i<25),in_online39=1,in_full_clean39=1) for i,k in enumerate(tr['sources'])])
    data={(r['model'],r['method'],float(r['threshold'])):r for r in csvrows('metrics.csv')}
    checks=[];fixed={};manifest={}
    with np.load(D/'stops80.npz') as trace:
        n=trace['n'];y=trace['y'];s0=n.cumsum()-n;t=position(n);g=stage(t)
        for key,pred,raw in load_predictions(O,manifest):
            fixed[key]={}
            for k in (1,2,3,5,1000):
                idx=s0+np.minimum(n,k)-1;fixed[key][k]=pred[idx]==y
            for m in METHODS:
                r=data[key,m,Q]
                p=transform(raw,g,f['models'][key],m)
                # Independent segmented search through the sorted list of crossings.
                hits=np.flatnonzero(p>=Q)
                first=np.r_[hits,len(p)][np.searchsorted(hits,s0)]
                cross=first<s0+n
                j=np.minimum(first,s0+n-1);stop=j-s0+1
                for suffix,arr in [('cross',cross),('stop',stop),('pred',pred[j]),('prob',p[j])]:
                    assert np.array_equal(arr,trace[key+'_'+m+'_'+suffix])
                assert (pred[j]==y).sum()==int(r['correct'])
                assert abs(stop.mean()-float(r['mean_strokes']))<1.e-10
                for part,b in [('cross',cross),('fallback',~cross),('all',np.ones(len(n),bool))]:
                    h=pred[j][b]==y[b];q=p[j][b]
                    ce,bs=calibration(q,h)
                    checks.append(dict(model=key,method=m,subset=part,count=int(b.sum()),accuracy=h.mean(),mean_confidence=q.mean(),ece=ce,brier=bs))
    assert manifest==meta['sources']
    savecsv(D/'reliability80.csv',checks)
    ece={(x['model'],x['method'],x['subset']):x['ece'] for x in checks}
    basis=['transformer','resnet18','densenet','convnext','gru','vit','geometry','point_iid','point_grouped','pair_iid','pair_grouped','committee25','committee39']
    L=['# 相同 80% 门槛下，谁先停，谁更准？','',
    '坐标 Transformer 原来比 ResNet-18 早停 0.052 笔。按已画笔数校准后，它平均多看 0.099 笔，总体准确率高 0.805 个百分点。ResNet-18 画完前就猜对的比例更高。原来“坐标模型更早认出来”的说法需要限定到具体模型与校准方式。','',
    '## 1　先看同样多的笔画','',
    '每张画看到规定笔数或画完就交卷，所有模型比较的是同一批 103,500 张图、同一时刻。这组表直接检验分类能力，不使用置信度。','',
    '模型|第一笔|最多两笔|最多三笔|最多五笔|画完','---|---|---|---|---|---']
    for key in basis:L.append('|'.join([names[key]]+[pct(x.mean()) for x in fixed[key].values()]))
    L+=['','坐标 Transformer 减 ResNet-18 的准确率差，按原画配对计算近似 95% 区间，单位为百分点。','']
    for k,h in fixed['transformer'].items():
        title='画完' if k==1000 else f'最多 {k} 笔'
        L.append('- '+title+'　'+interval(paired(h,fixed['resnet18'][k],100)))
    L+=['','## 2　都在第一次达到 80% 时交卷','',
    '画完仍未达标时用最后一笔答案。总体准确率和平均笔数用全部画计算。达标包括恰在最后一笔达到。提前且答对要求严格早于末笔，以全部画为分母。','',
    '模型|原笔数|校准后笔数|原准确率|校准后准确率|达标比例|达标者准确率|提前且答对占全部','---|---|---|---|---|---|---|---']
    for key in basis:
        b=data[key,'raw',Q];c=data[key,'stroke',Q]
        L.append('|'.join([names[key],f"{float(b['mean_strokes']):.4f}",f"{float(c['mean_strokes']):.4f}",pct(float(b['accuracy']))]+[pct(float(c[k])) for k in ['accuracy','cross_rate','cross_accuracy','early_correct_all']]))
    L+=['','## 3　换门槛后，差别是否还在？','',
    '分笔次校准。最后两列是坐标 Transformer 减 ResNet-18，配对单位为原画。区间只反映固定模型下测试样本的波动，未覆盖重新训练和反复探索的不确定性。','',
    '门槛|坐标笔数|坐标准确率|ResNet 笔数|ResNet 准确率|笔数差 [95%]|准确率差，点 [95%]','---|---|---|---|---|---|---']
    for r in csvrows('paired.csv'):
        if r['method']!='stroke' or r['reference']!='resnet18':continue
        q=float(r['threshold']);a1=data['transformer','stroke',q];b1=data['resnet18','stroke',q]
        ci=lambda k:interval([float(r[k+j]) for j in ['','_low','_high']])
        L.append('|'.join([pct(q),f"{float(a1['mean_strokes']):.4f}",pct(float(a1['accuracy'])),f"{float(b1['mean_strokes']):.4f}",pct(float(b1['accuracy'])),ci('strokes'),ci('accuracy_pp')]))
    L+=['','## 4　校准有没有起作用？','',
    '输入为模型当前最高分和已画笔数。目标是这一笔猜对记 1、猜错记 0。使用 24,150 张验证图、119,830 个可见前缀，按第 1、2、3、4、5、6–8 和 9 笔以上分组。每组按原分数分至多 64 档，用每档实际正确率映射分数。若高分档正确率反而更低，就合并相邻档，再做线性插值。只改分数，不改各笔的类别。全局校准不划分笔次，是独立对照。没有使用未来总笔数或测试标签来学习映射。','',
    'ECE 表示把分数分到 15 个等宽区间后，各组平均置信度和实际正确率的绝对差，按样本数加权。越小越好。逐笔统计包含每个时刻。首次达标只看第一次达标的画。全部交卷还包括低于门槛的末笔答案。三者不是同一批预测。','',
    '模型|方法|平均笔数|准确率|逐笔 ECE|首次达标 ECE|全部交卷 ECE','---|---|---|---|---|---|---']
    for key in ['transformer','resnet18','densenet','convnext','committee25','committee39']:
        for method,title in zip(METHODS,['原分数','全局校准','分笔次校准']):
            r=data[key,method,Q]
            L.append('|'.join([names[key],title,f"{float(r['mean_strokes']):.4f}",pct(float(r['accuracy'])),pct(float(r['prefix_ece'])),pct(ece[key,method,'cross']),pct(ece[key,method,'all'])]))
    L+=['','坐标 Transformer 和 ResNet 的逐笔误差都缩小，但纳入画完仍未达标的样本后，全部交卷的误差反而变大。校准改善了可见前缀上的可靠性，不能保证最终所有交卷样本也校准良好。阈值 80% 是最低要求，所以达标一组的平均正确率可以超过 80%。','',
    '验证原画与测试 ID 已核对无交集。旧实验对验证集已有复用，测试集也用于过往探索。新映射与 7 个阈值在本轮看校准后的测试结果前冻结。所有模型的 80% 首次越线、答案和笔数已用另一种查找方式重算核对。','',
    '[全部指标](metrics.csv) · [同画配对](paired.csv) · [各笔表现](by_stroke.csv) · [达标与未达标分开核验](reliability80.csv) · [校准代码](../../study/calibrate_confidence.py)','']
    (D/'校准后对照.md').write_text('\n'.join(L),encoding='utf8')
    print('\n'.join(L[8:13]+L[24:29]))
    print([(k,round(ece[k,'raw','cross']*100,3),round(ece[k,'stroke','cross']*100,3)) for k in basis[:4]])
    print('verified',len(checks))
if __name__=='__main__':main()
