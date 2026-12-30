import csv,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as p
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
O=Path(__file__).resolve().parent
def read(name):
    with (O/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
data=read('summary.csv');pairs=read('paired.csv')
def get(k,m,f):
    return float(next(r[f] for r in data if r['budget']==k and r['method']==m))
navy='#142d46';muted='#455e73';teal='#00766e';orange='#b2552c';grid='#dce6ea'
font='C:/Windows/Fonts/msyh'
def fp(size,b=False):return FontProperties(fname=font+('bd.ttc' if b else '.ttc'),size=size)
fig=p.figure(figsize=(12,6.5),facecolor='white')
def label(x,y,words,size,c=navy,b=False):fig.text(x,y,words,fontproperties=fp(size,b),color=c,va='center')
label(.05,.921,'早停策略如何改变答题结果？',21,navy,True)
label(.05,.849,'同一 LSTM 分类器    /    345 类    /    12,075 张验证画    /    三个种子',11,muted)
label(.05,.75,'三笔目标下的准确率',14,navy,True)
label(.365,.749,'实际均笔',10,muted)
label(.517,.75,'多步等待相对 Mori 的准确率变化',14,navy,True)
label(.841,.749,'均笔差',10,muted)
a=fig.add_axes([.157,.239,.192,.437])
ms=['WaitReturn','Mori','FrameExit','Confidence','fixed','SPN']
names=['多步等待','Mori','监督退出门','置信度','固定三笔','原 SPN']
a.set(xlim=(50,71),ylim=(5.5,-.5),xticks=[50,55,60,65,70],yticks=[])
a.grid(axis='x',color=grid,linewidth=.8)
for j,(m,name) in enumerate(zip(ms,names)):
    x=get('3',m,'acc_pct');y=get('3',m,'mean');c=navy if j<2 else muted
    a.text(49.05,j,name,ha='right',va='center',color=c,fontproperties=fp(10.5,j<2))
    a.scatter(x,j,s=59,color=c,zorder=3)
    a.text(x+.75,j,f'{x:.2f}',ha='left',va='center',color=c,fontproperties=fp(10,j<2))
    a.text(74.8,j,f'{y:.3f}',ha='center',va='center',color=muted,fontproperties=fp(10))
b=fig.add_axes([.639,.239,.185,.437])
b.set(xlim=(-.35,1.85),ylim=(5.5,-.5),xticks=[0,.5,1,1.5],yticks=[])
b.grid(axis='x',color=grid,linewidth=.8)
b.axvline(0,c=muted,lw=1)
for j,r in enumerate(x for x in pairs if x['method']=='WaitReturn' and x['base']=='Mori' and x['budget'] in ['2','3']):
    x,lo,hi,delta=[float(r[key]) for key in ['delta_pp','ci_low','ci_high','step_gap']]
    c=teal if r['strict']=='True' else orange
    y=j//2+3*(j%2)
    b.hlines(y,lo,hi,color=c,lw=2);b.scatter(x,y,s=48,color=c,zorder=3)
    b.text(-.44,y,('两笔' if y<3 else '三笔')+'  ·  '+r['seed'],ha='right',va='center',fontproperties=fp(10),color=muted)
    b.text(2.04,y,f'{delta:+.4f}',ha='left',va='center',fontproperties=fp(10),color=c)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x',length=0,labelsize=9,colors=muted)
a.set_xlabel('总体准确率（%）',fontproperties=fp(10),color=muted)
b.set_xlabel('差值及逐画配对 95% 区间（百分点）',fontproperties=fp(10),color=muted)
label(.05,.093,'左图为三种子均值。右图按种子列出对照，正值表示多步等待答对更多。',10,muted)
label(.05,.043,'右图绿色为严格对齐',10,teal,True)
label(.212,.043,'橙色未严格对齐',10,orange,True)
label(.355,.043,'校准与评估均检查目标偏差和策略间笔数差，容差 0.01 笔。',10,muted)
fig.savefig(O/'stopping.png',dpi=155)
fig.savefig(O/'preview.png',dpi=86)
