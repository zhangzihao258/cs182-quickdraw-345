from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,numpy as np
E=Path(__file__).resolve().parent
cases=json.loads((E/'cases.json').read_bytes());pixels=np.load(E/'case_pixels_private.npy')
def font(n,bold):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',n)
navy='#182F43';teal='#007665';red='#AE442C';grey='#506778';rule='#D6E2E8'
im=Image.new('RGB',(1760,1440),'white')
d=ImageDraw.Draw(im)
def text(x,y,s,size=28,c=navy,b=False,align='lm'):
    d.text((x,y),s,fill=c,font=font(size,b),anchor=align)
text(72,73,'早一笔或晚一笔，答案会怎样变？',49,navy,True)
text(72,143,'同一 LSTM 分类器   /   三笔均值目标   /   种子 5512   /   全部 12,075 张画中，净多答对 140 张',28,grey)
d.rounded_rectangle((65,196,1695,272),12,fill='#EFF4F6')
cols=[688,1100,1502]
text(99,232,'与 Mori 相比',28,navy,True)
for x,title in zip(cols,['Mori 交卷时','加入历史统计后交卷时','画完及真实类别']):
    text(x,232,title,27,navy,True,'mm')
names=['多等一笔，改对','少看一笔，仍答对','少看一笔，改错','多等一笔，改错']
translation=dict(motorbike='摩托车',dumbbell='哑铃',helicopter='直升机',chandelier='吊灯',grapes='葡萄',camouflage='迷彩',**{'light bulb':'灯泡'})
for j,a in enumerate(cases):
    top=282+j*256
    if j:d.line((70,top-5,1690,top-5),fill=rule,width=2)
    text(97,top+87,names[j],34,teal if j<=1 else red,True)
    text(97,top+151,'验证行号  '+str(a['eval_row']),24,grey)
    for col,(name,t) in enumerate([(a['mori'],a['mori_t']),(a['new'],a['new_t']),(a['true'],a['n'])]):
        x=cols[col]
        pix=Image.fromarray(255-pixels[j,col]).resize((170,170),Image.Resampling.LANCZOS)
        im.paste(pix,(x-85,top+11))
        c=navy if col==2 else teal if name==a['true'] else red
        text(x,top+211,f'{t} 笔  ·  {translation[name]}',28,c,True,'mm')
d.line((70,1305,1690,1305),fill=rule,width=2)
text(76,1354,'两种策略都在画完前停止，时刻相差一笔。按结果分组后，各取验证集行号居中的一例。',24,grey)
text(76,1397,'图中每个前缀按当时可见笔画单独缩放。右侧终图只供核对，案例数量不代表发生频率。',24,grey)
im.save(E/'examples.png')
im.resize((968,792),Image.Resampling.LANCZOS).save(E/'preview.png')
