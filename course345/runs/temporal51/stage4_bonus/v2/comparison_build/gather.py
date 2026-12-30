import json,csv,re,statistics,collections,math
from pathlib import Path
W=Path(__file__).resolve().parent
R=Path('runs/temporal51'); T=R/'stage3_stop'; D=W.parent; Q=D/'quick_exit'
def read(p):return json.loads(p.read_bytes())
def csvs(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def pc(v):return float(v)/100 if v not in [None,'','—'] else None
def sel(a,**fields):return [x for x in a if all(x[k]==v for k,v in fields.items())]
def one(a,**fields):
 z=sel(a,**fields);assert len(z)==1,fields;return z[0]
def cv(x):return (pc(x['acc_pct']),float(x.get('mean',x.get('mean_strokes'))),pc(x['early_wrong_pct']),pc(x['early_correct_pct']))
def jc(x):return (x['accuracy'],x['mean'],x['early_wrong'],x['early_right'])
def fmt(m):
 return [m.get(k,(None,None,None,None)) for k in ('2','3','5','80')]
out=[]
def add(group,model,policy,fx,m,match,rel,src,N=12075,top5=None):
 a,b,c,f=fmt(m)
 out.append([group,model,policy,fx.get('3'),b[0],b[1],match,b[2],fx.get('full'),a[0],a[1],c[0],c[1],f[0],f[1],fx.get('1'),fx.get('2'),fx.get('5'),b[3],top5,N,rel,src])
def strict(met,method):
 baseline=sel(met,method='Mori',budget='3')
 num=0
 for b in baseline:
  v=one(met,method=method,budget='3',seed=b['seed'])
  ok=abs(float(v['mean'])-float(b['mean']))<=.01
  for rr in [b,v]:
   target=float(rr['target_cal']);mu=float(rr['mean'])
   ok &= max(abs(float(rr['cal_mean'])-target),abs(mu-target),abs(mu-2.5662111801242236))<=.01
  num+=int(ok)
 assert len(baseline)==3
 return str(num)+'/3' if method!='Mori' else '基准'
def budgets(a,m):
 return {('80' if x['budget']=='tau80' else x['budget']):cv(x) for x in sel(a,method=m)}
raw=csvs(D/'early_and_final/mean.csv')
def fixed(name):
 return {x['policy'].lstrip('k'):pc(x['acc_pct']) for x in sel(raw,model=name) if x['policy'] in ('k1','k2','k3','k5','full')}
L=fixed('LSTM')
old=csvs(Q/'summary.csv');hist=csvs(Q/'extend/history/summary.csv')
names={'HistoryMori':'历史统计 + Mori','Mori':'Mori 线性','Confidence':'置信度','SPN':'SPN 策略梯度','FrameExit':'FrameExit 改编','Correct':'预测当前正确性','WaitReturn':'多步等待','Scalar':'多步等待，基础特征','Shape':'几何多步等待','OneStep':'几何单步等待','Anchored':'几何多步 + Mori','Posterior':'几何与概率分布','PosteriorMori':'几何与概率分布 + Mori','History':'历史统计，不加 Mori'}
for m in ('HistoryMori','Mori','PosteriorMori','Anchored','History','Confidence','SPN','FrameExit','Correct','WaitReturn','Scalar','Shape','OneStep','Posterior'):
 src=Q/'extend/history' if sel(hist,method=m) else Q
 scores=hist if src!=Q else old
 mc=csvs(src/'metrics.csv'); match=strict(mc,m)
 z=budgets(scores,m)
 for b,r in z.items():
  runs=sel(mc,method=m,budget='tau80' if b=='80' else b)
  assert len(runs)==3 and abs(statistics.mean(pc(rr['acc_pct']) for rr in runs)-r[0])<1e-10
 add('任务四','灰度 R18 + LSTM',names[m],L,z,match,'三种子均值，G-only。'+m,('任务四历史统计' if src!=Q else '任务四门控')+' summary.csv')
for model in ('multi','single'):
 a=sel(csvs(Q/'progressive/summary.csv'),model=model)
 fx={x['budget']:pc(x['acc_pct']) for x in sel(a,method='fixed')}
 for m in ['Mori','Confidence']:
  match=strict(sel(csvs(Q/'progressive/metrics.csv'),model=model),m)
  add('任务四',('多尺度注意力' if model=='multi' else '单尺度注意力'),names[m],fx,budgets(a,m),match,'灰度 R18，4 轮，三种子均值','任务四 progressive summary.csv')
for key,name in [('ResNet18','ResNet-18 灰度'),('TRN_R3','TRN R3 有序历史')]:
 add('任务四',name,'固定笔数及置信度 0.80',fixed(key),{'80':cv(one(raw,model=key,policy='conf80'))},None,'前 3 笔训练，之后为滑窗外推' if key=='TRN_R3' else 'G-only 冻结分类器，种子共享','任务四 early_and_final mean.csv')
for k,name in [('R1','仅当前帧'),('R2','历史均值'),('R4','打乱历史')]:
 a=[read(D/f'run{i}/trn/results.json')['budget'] for i in [5511,5512,5513]]
 fx={s:statistics.mean(pc(x[s]['accuracy_pct'][k]) for x in a) for s in ['1','2','3']}
 add('任务四','TRN '+k+' '+name,'固定笔数',fx,{},None,'三种子均值，最多三笔','任务四 TRN results.json')
for root,tag,model in [(T/'ga_mixed50','任务三','坐标 Transformer G+A'),(T,'任务三旧版','坐标 Transformer Combo')]:
 c=read(root/'course.json')['confirmation']
 fx={str(x['k']):x['accuracy'] for x in c['fixed']}
 v=read(root/'validation/metrics.json')
 if root!=T:
  for k,z in read(T/'meta_ga_v1/metrics.json').items():
   for j,o in z['models'].items():
    if j in v[k]['models']:assert abs(o['accuracy']-v[k]['models'][j]['accuracy'])<1e-9
    v[k]['models'][j]=o
 for code in ['Meta8','Mori_Linear','Confidence','Meta6','Equal8','Wait_MLP_history','Causal_GRU_history','Wait_MLP','Causal_GRU','Causal_LSTM','Causal_TCN','Causal_Transformer','Causal_GRU_2step','StopEns_RNN','StopEns_Temp4','StopEns_All6','Temperature','Margin']:
  if code not in v['k3']['models']:continue
  m={k.replace('raw80','80').lstrip('k'):jc(x['models'][code]) for k,x in v.items() if code in x['models']}
  b=v['k3']['models']['Mori_Linear'];z=v['k3']['models'][code]
  ok=z['matched'] and b['matched'] and abs(b['mean']-z['mean'])<=.01
  add(tag,model,{'Mori_Linear':'Mori 线性','Confidence':'置信度'}.get(code,code),fx,m,'基准' if code=='Mori_Linear' else ('通过' if ok else '未对齐'),'原策略汇总，非三次独立评估','任务三 '+('G+A' if root!=T else 'Combo')+' course 与 metrics',top5=c['fixed'][-1]['top5'])
base=R/'stage2_baseline'
for t in csvs(base/'roster.csv'):
 if not t['tune_top1_pct_5511']:continue
 x=t['id'];external=x=='tiny'
 add('任务二外训' if external else '任务二',t['method'],'整图固定融合' if x=='trv442' else '整图识别',{'full':pc(t['tune_top1_pct_5511'])},{},None,'ImageNet 初始化，单列参考' if external else ('传统基线' if x in ('hog','geom') else 'G+A，整图调参组，种子 5511'),'任务二 roster.csv',34500,pc(t['tune_top5_pct_5511']))
for t in csvs(Path('docs/temporal51_snapshot/fusion_scores.csv')):
 if t['model'] in ['global','dynamic']:
  add('任务二','坐标 + R18 + ViT','全局学习权重' if t['model']=='global' else '逐画动态权重',{'full':pc(t['top1_pct'])},{},None,'G+A，整图调参组，种子 5511','任务二 fusion_scores.csv',int(t['n']),pc(t['top5_pct']))
for t in csvs(R/'augmentation/final_abc/summary.csv'):
 if t['model']=='mean':continue
 arm=t['arm'];note='基础几何' if arm=='G' else '基础几何及'+ '、'.join({'A':'形变','B':'单笔移动','C':'断墨'}[k] for k in arm)
 add('任务一','笔序 CNN' if t['model']=='order' else '坐标 Transformer','G'+('' if arm=='G' else '+'+arm),{'3':pc(t['acc'])},{},None,'小样本续训，'+note,'任务一 final_abc summary.csv',3450)
# Previously published aggregate results only. No test loader.
report=Path('docs/temporal51_report.md').read_text(encoding='utf8').splitlines()
legacy={}
for line in report:
 if not line.startswith('|') or not re.match(r'^\|\s*\**\x60',line):continue
 token=line.split(chr(96))[1]
 cells=[v.strip().replace('*','') for v in line.split('|')[1:-1]]
 if len(cells) not in [6,7] or not re.match(r'^\d+([.]\d+)?%$',cells[1]):continue
 name=token.replace('新 · ','').replace(' · 新','')
 fx={'full':pc(cells[1][:-1])}
 if len(cells)==7:fx['3']=pc(cells[2].rstrip('%'))
 top=None
 for key,source in [('Stroke Causal','stroke_gru_24'),('Causal-LSTM','lstm_24'),('Temp-3ch','r18_temp3ch'),('1D-TCN (','tcn1d_24')]:
  if key in name:
   curves=read(Path('outputs/temporal51')/(source+'_results.json'))['curves']
   assert abs(fx['full']-curves[-1]['acc'])<.0001
   fx.update({str(t['k']):t['acc'] for t in curves});top=curves[-1]['top5']
 if name.startswith('Coord Transformer'):
  s=read(Path('outputs/temporal51/policy_zoo_results.json'))['single_tr50_combo']
  fx.update({k:v['acc'] for k,v in s['fixed'].items()});fx['full']=s['full_acc']
 tau=re.search(r'([\d.]+)%\s*@\s*([\d.]+)',cells[-3])
 m={'80':(pc(tau[1]),float(tau[2]),None,None)} if tau else {}
 legacy[name]=(fx,m,top)
 add('历史测试',name,'固定笔数及置信度 0.80' if tau else '固定笔数',fx,m,None,'仅引用已汇报的干净画结果','temporal51 报告第二节及曲线',103500,top)
assert len(legacy)==19,list(legacy)
for line in report:
 if not line.startswith('|') or ' / ' not in line or 'pp' not in line or chr(96) not in line:continue
 vals=re.findall(r'([\d.]+)%\s*/\s*([\d.]+)%',line.replace('*',''))
 if len(vals)!=5:continue
 token=line.split(chr(96))[1]
 name=next((x for x in legacy if x==token),None)
 if not name:name=next(x for x in legacy if x.startswith({'Coord Transformer':'Coord Transformer (','1D-TCN (24ep)':'1D-TCN (','ResNet-18 Temp-3ch':'ResNet-18 (128px Temp'}[token]))
 fx,_,top=legacy[name]
 for strategy,(k3,k8) in zip(['置信度','Mori 线性','Wait_MLP','GRU 或 LSTM 最优','StopEns 融合'],vals):
  add('历史测试',name,strategy,fx,{'3':(pc(k3),None,None,None),'80':(pc(k8),None,None,None)},'未核验','旧表未逐策略列出实际均笔','temporal51 报告第三节',103500,top)
assert len(set(tuple(x[:3]) for x in out))==len(out)
for row in out:
 for i in [3,4,7,8,9,11,13,15,16,17,18,19]:
  assert row[i] is None or 0<=row[i]<=1,row
print(len(out),collections.Counter(r[0] for r in out))
for i,v in enumerate(out):
 if i<22 or v[2] in ['Meta8','Mori 线性'] and v[0]=='任务三':
  print(i+8,v[1],v[2],*[round(t,5) if type(t)==float else t for t in v[3:9]])
(W/'rows.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False),encoding='utf8')
