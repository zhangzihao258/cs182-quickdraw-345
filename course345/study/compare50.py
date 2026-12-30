"""Recompute and compare all causal decision traces, paired by drawing."""
from audit32 import O,read,digest,put,interval,np
from spend49 import load,B,stats
import saver50 as S,pace50 as P
R=O/'round50';R.mkdir(exist_ok=True)
tags={'calibration':'校准','validation':'编辑验证','clean':'干净测试','iid':'第四组随机','cluster':'第四组聚集','second':'第二组','third':'第三组'}
def verify(module):
    D=module.D;f=read(D/'frozen.json');r=read(D/'results.json')
    assert r['frozen']==digest(D/'frozen.json') and f['code']==r['code']
    for k,h in f['code'].items():assert digest(S.Path(__file__).with_name(k+'.py'))==h
    is_s=module is S
    if is_s:
        model,m,h=S.train(S.inputs('calibration'),S.inputs('validation'))
        assert np.allclose(model['clean'],f['models']['clean']) and np.allclose(model['risk'],f['models']['risk'])
        assert f['params']==S.calibrate(S.inputs('calibration'),m,model)
    else:assert P.fit(P.get('calibration'))==f['params']
    seen=set()
    for tag in tags:
        rec=f[tag] if tag in f else r['records'][tag]
        d=module.inputs(tag) if is_s else P.get(tag)
        path=D/(tag+('_decisions' if is_s else '_t')+'.npz')
        assert rec['source']==digest(D/(tag+'.npz')) and rec['sha']==digest(path)
        if tag in f:seen.update(d['ids'].tolist())
        else:assert not seen.intersection(d['ids'].tolist())
        with np.load(path) as z:
            assert np.array_equal(z['ids'],d['ids'])
            if is_s:
                use=m if tag=='calibration' else h if tag=='validation' else np.ones(len(d['n']),bool)
                assert np.array_equal(z['hold'],use)
                zz=S.replay(d,f['models'],f['params'])
                sub=dict(y=d['y'][use],n=d['n'][use],old=d['old'][np.repeat(use,d['n'])],g=d['g'])
                for k,v in zz.items():
                    assert np.array_equal(v,z[k]) and stats(sub,v[use])==rec['stats'][k]
            else:
                for k,q in f['params'].items():
                    v=P.run(d,k.split('_')[1],q)
                    assert np.array_equal(v,z[k]) and P.summarize(d,v)==rec['stats'][k]
                with np.load(S.D/(tag+'_decisions.npz')) as a:
                    for x,y in [('same_paired','paired'),('more_once','extra')]:assert (z[x][:,None]==a[y]).all()
    return f,r
def ratio(m,a,b):
    base=m.mean(1);d=((a*1.-b)*m).mean(1);avg=d.mean()/base.mean()
    e=1.96*(d-avg*base).std(ddof=1)/len(d)**.5/base.mean()
    return f'{100*avg:+.2f} [{100*(avg-e):+.2f}, {100*(avg+e):+.2f}]'
def audit(mod,pairs):
    out=['','## 同一张画上，哪些差异能重复观察到？','',
        '差值单位为百分点。干净图用 103,500 张全量测试图，扰动测试每组 10,350 张，每图八种编辑。九版全对要求原图与八版都对。提前错指任一编辑版比原图更早交卷且猜错，差值仅在两个策略原图都答对时计算。按原画配对，先平均同画所有随机重复，再给近似 95% 区间。组别有复用，区间未校正多重比较。','',
        '组别|左减右|准确率差|九版全对差|共同原图答对时的提前错差','---|---|---|---|---']
    cases=[]
    for tag in list(tags)[2:]:
        d=load(tag);s=d['n'].cumsum()-d['n']
        with np.load(mod.D/(tag+('_decisions' if mod is S else '_t')+'.npz')) as z:
            def parts(k):
                t=z[k].reshape(len(s),-1)
                hit=d['old'][s[:,None]+t-1]==d['y'][:,None]
                if tag=='clean':return hit.mean(1)
                t=t.reshape(-1,9,t.shape[1]);h=hit.reshape(t.shape)
                return h[:,0],h[:,1:].mean((1,2)),h.all(1).mean(1),~h[:,1:]&(t[:,1:]<t[:,:1]),t
            for x,y in pairs:
                if tag=='clean':
                    out.append(f"干净测试|{x} − {y}|{interval(parts(x),parts(y))}|—|—")
                    continue
                a,c,e,g,t=parts(x);b,j,l,v,u=parts(y);m=a&b
                out.append('|'.join([tags[tag],x+' − '+y,interval(c,j),interval(e,l),ratio(m,g.any(1),v.any(1))]))
                if tag=='iid' and (x,y)==pairs[0]:
                    for bad,other in [(g,v),(v,g)]:
                        for i in np.flatnonzero(m[:,0]&bad[:,:,0].any(1)&~other[:,:,0].any(1))[:2]:
                            o=bad[i,:,0].argmax()+1;idx=9*i+o
                            cases.append(f"{d['ids'][idx]}|{d['y'][idx]}|{o}|{u[i,0,0]} / {u[i,o,0]}|{t[i,0,0]} / {t[i,o,0]}|{d['old'][s[idx]+u[i,o,0]-1]} → {d['old'][s[idx]+t[i,o,0]-1]}")
    return out+['',f'第四组随机排列的实际例子，第一组随机数，{pairs[0][1]} → {pairs[0][0]}。编号与类别沿用数据索引。','',
        '原图编号|真类|编辑编号|原方案原图 / 改图笔数|新方案原图 / 改图笔数|改图答案变化','---|---|---|---|---|---']+cases
def tables(mod,f,r):
    out=['','## 逐项对照','',
         '每档只在校准原图上对齐开销，测试可能偏移。表中提前错以各策略自己原图答对为分母。所有策略沿用同一坐标 Transformer 与图像 ResNet-18，均从课程数据训练。最终答案始终由两者前五名按 75 比 25 合并。','',
         '方法|校准准确率 %|校准笔数|验证九版全对 %|测试准确率 %|测试笔数|第四组随机编辑准确率 %|编辑笔数|九版全对 %|提前错 %','---|---|---|---|---|---|---|---|---|---']
    for k,a in f['calibration']['stats'].items():
        b=f['validation']['stats'][k];c=r['records']['clean']['stats'][k];e=r['records']['iid']['stats'][k]
        out.append(f"{k}|{100*a['acc']:.3f}|{a['cost']:.5f}|{100*b['robust']:.3f}|{100*c['acc']:.3f}|{c['cost']:.5f}|{100*e['edit']:.3f}|{e['spent']:.5f}|{100*e['robust']:.3f}|{100*e['early']:.3f}")
    out+=['',f"复用缓存，远端提取 {read(mod.D/'export.json')['seconds']:.2f} 秒，校准和验证 {f['seconds']:.2f} 秒，测试 {r['seconds']:.2f} 秒。不含分类器训练与推理。所有时间和指标已从逐图记录重算。".replace('所有时间和指标','所有停笔时刻和指标')]
    return out
def main():
    f,r=verify(S);m=f['models']
    assert f['winner']=='paired'
    L=['# 学习少看一笔的代价，能安全地省笔吗？','',
    '没有找到通过验证约束的新规则。预测提前交卷损失可以提高普通图平均准确率，但在首笔被改动时更容易提前答错。保留原风险等待 paired。',
    '',
    '每张画原本准备交卷时，如果原答案与只看当前概率的重排答案不同，强制再看一笔再交卷，记作 extra。额外笔数从其他画中省回。只有普通等待允许提交、风险等待还想继续且四种读法一致时才考虑省笔。只允许用此刻和上笔的概率与已见笔数。没有下一笔时返回当前答案。',
    '',
    f"校准原画每类 35 张拟合、35 张定门槛。{m['n_clean']} 个可省笔时刻学习立即猜错的概率、继续后的净纠错以及预计节省笔数。净纠错标签为继续后答对减现在答对。用标准化特征做二次惩罚为 80 的线性最小二乘。每类另有 5 组编辑用于拟合提前错风险，5 组单独验证。{m['n_edit']} 个可省笔编辑中，新增提前错 {m['risk_hist'][2]} 个，减少 {m['risk_hist'][0]} 个。原图参照只用在构造训练标签和评价。",
    '',
    'uniform 均匀随机，stable 优先上笔也猜同类，confidence 优先当前两路加权支持高，now 优先预测当前错误少。net 按预计净纠错除以预计省下的笔数从低到高分配。risk 在分子再加一半预计新增提前错。shuffled 在相同笔序打乱风险标签。16 次重复使用共同随机数。验证要求校准平均笔数差小于 0.001、校准准确率最多降 0.1 点、验证编辑开销最多多 0.02 笔且提前错最多多 0.1 点，再按九版全对率选。']
    L+=tables(S,f,r)+audit(S,[('risk','paired'),('risk','net'),('risk','shuffled'),('risk','uniform'),('now','paired')])
    put(R/'学习省笔代价.md','\n'.join(L)+'\n')
    f,r=verify(P)
    L=['# 多花一点笔数，分歧续看比统一推迟有用吗？','',
       '沿用已冻结的风险等待分数。分数达到门槛就交卷。一次改动只调一个门槛，分歧条件仅看原回答与当前概率重排的答案是否一致。所有原规则的停笔时刻均与原缓存逐图一致。',
       '',
       'paired 只调统一门槛。once 在触发交卷且分歧时再等一笔，随后强制提交。light、mid、high 在分歧时分别把交卷分数减 0.005、0.02、0.08，后续仍可继续等。reverse 反向加 0.02。画完时均返回末笔回答。',
       '',
       'same 档匹配原规则在 24,150 张校准原画上的平均笔数，more 档匹配不另省笔直接续看一笔的平均开销。用二分法重定门槛，同档校准总笔数最多差四笔。校准准确率至多降 0.1 点、验证编辑至多多看 0.02 笔且提前错至多增加 0.1 点，再按 3,450 组验证九版全对率挑选。两档分别选中 '+f['choices']['same']+' 和 '+f['choices']['more']+'。原验证和测试多次用于研究，当前属于探索。']
    L+=tables(P,f,r)+audit(P,[('same_once','same_paired'),('more_once','more_paired'),('more_mid','more_paired'),('more_paired','same_paired')])
    put(R/'同成本分歧续看.md','\n'.join(L)+'\n')
    print('\n'.join(u for u in L if u.startswith(('干净测试|','第四组随机|'))))
if __name__=='__main__':main()
