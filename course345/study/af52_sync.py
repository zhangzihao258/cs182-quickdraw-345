"""Mirror this finite queue only. No starts, resubmissions, or scheduler configuration."""
from af52_plan import JOBS,ARMS,EPOCHS,N,BS,sha,read,write
from fixed_confidence import O,Path,np,savecsv,stop
from fast_sync import REMOTE,put
from calibrate_confidence import paired
import base64,json,gzip,sys,time,os,traceback
D=O/'af52';D.mkdir(exist_ok=True)
REMOTE_DIR=REMOTE+'/runs/af52'
SUMMARY="""from pathlib import Path
import base64,json,gzip,hashlib,time,os
data={};bins={}
for p in Path('.').rglob('*'):
    if p.is_symlink() or not p.is_file():continue
    if p.name in ['run.log','queue.log','prepare.log','pilot_resnet18.log','pilot_transformer.log']:
        data[str(p)]=p.read_text(errors='replace')[-50000:]
    elif p.suffix=='.json' and p.name!='frozen.json':
        data[str(p)]=p.read_text()
    elif p.name in ['frozen.json','trace.npz','heads.pt','model.pt'] and (p.parent/'results.json').exists():
        with p.open('rb') as f:bins[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
pid=int(Path('queue.pid').read_text())
active=Path(f'/proc/{pid}/cmdline')
alive=active.exists() and b'study.af52_queue' in active.read_bytes()
print(base64.b64encode(gzip.compress(json.dumps([data,bins,alive,pid]).encode())).decode())"""
def sync(l):
    msg=l.run_remote("cd "+REMOTE_DIR+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+SUMMARY+"\nPY",timeout=80)
    data,bins,alive,pid=json.loads(gzip.decompress(base64.b64decode(msg.strip().splitlines()[-1])))
    for k in list(data)+list(bins):assert D.resolve() in (D/k).resolve().parents
    for k,v in data.items():
        f=D/k;f.parent.mkdir(parents=True,exist_ok=True)
        tmp=f.with_suffix('.copy')
        tmp.write_bytes(v.encode());tmp.replace(f)
    write(dict(alive=alive,pid=pid,when=time.strftime('%F %T')),D/'status.json')
    for k,h in sorted(bins.items(),key=lambda r:('model.pt' in r[0],r[0])):
        f=D/k
        if f.exists() and sha(f)==h:continue
        tmp=f.with_suffix('.download')
        l.download_file(REMOTE_DIR+'/'+k,tmp,timeout=280)
        assert sha(tmp)==h
        tmp.replace(f)
    return alive
def verify(d):
    r=read(d/'results.json');f=read(d/'frozen.json')
    assert r['frozen']==sha(d/'frozen.json') and f['q']==.8 and f['plan']==sha(D/'plan.json')
    assert sha(d/'trace.npz')==r['trace'] and sha(d/'heads.pt')==f['heads']
    if 'old50' not in d.parts:
        assert sha(d/'model.pt')==f['model']
        z=read(d/'trained.json')
        assert z['history']==sha(d/'history.json') and z['config']==sha(d/'config.json')
        assert len(read(d/'history.json'))==EPOCHS
    with np.load(d/'trace.npz') as z:
        ids,y,n=z['ids'],z['y'],z['n']
        assert len(np.unique(ids))==103500 and np.all(np.bincount(y)==300)
        with np.load(O/'fixed_confidence/primary_traces.npz') as ref:
            for k in ['ids','n','y']:assert np.array_equal(z[k],ref[k])
        s=n.cumsum()-n;out={}
        for k,metrics in r['metrics'].items():
            p=z[k+'_p'];hits=np.flatnonzero(p>=.8);end=s+n-1
            first=np.r_[hits,len(p)][np.searchsorted(hits,s)]
            j=np.minimum(first,end);t=j-s+1;hit=z['pred'][j]==y
            assert np.array_equal(t,z[k+'_t']) and hit.sum()==metrics['correct']
            assert t.mean()==metrics['mean_strokes'] and ((t<n)&hit).sum()==metrics['correct_early']
            assert (first<=end).mean()==metrics['cross_rate']
            assert (z['pred'][s+np.minimum(n,3)-1]==y).mean()==metrics['fixed3']
            assert (z['pred'][end]==y).mean()==metrics['full_accuracy']
            out[k]=(t,hit,(t<n)&hit)
    return out
def ci(x,y,factor):
    a,b,c=paired(x,y,factor);return f'{a:+.3f} [{b:+.3f}, {c:+.3f}]'
def report():
    info=read(D/'status.json');summary=read(D/'prepared.json')
    assert sha(D/'plan.json')==summary['plan']
    lines=['# A–F 训练与校准后 80% 停止','',f"最近同步 {info['when']}（北京时间）。"+('队列进程在线。' if info['alive'] else '队列进程已退出，请结合完成数与日志判断。'),
        '','两种架构各六种采样，再加八个特征对照。每组 16 轮，7,728,000 次输入、27,600 次参数更新。每组最初 12 步会保存模型、优化器和随机状态，继续时从第 13 步开始。只将最终模型的独立测试结果列入主表。','',
        '模型|组别|完整轮数|已确认更新步数|状态|训练时未画完比例|校准后平均笔数|总体准确率|达标准确率|提前且正确|前三笔|完整图',
        '---|---|---|---|---|---|---|---|---|---|---|---']
    history=['','## 历史预测消融','',
        '同一笔的候选类别固定，停止笔数改变时最终答案可能不同。direct 校准当前最高分，current 用当前前五名分数和已见笔数预估正确性，history 加上上一笔概率、同类支持和变化，shuffled 在同一笔次内打乱训练时的历史信息。历史只影响交卷时间。','',
        '模型|组别|停止分数|平均笔数|总体准确率|提前且正确|达标占比|达标准确率','---|---|---|---|---|---|---|---']
    old=['','## 旧 50 轮模型的流程核验，单列','',
        '这些模型是上一批 B 方案，轮数、种子和批量不同，未计入新实验。','',
        '模型|组别|停止分数|平均笔数|总体准确率|提前且正确|达标占比|达标准确率','---|---|---|---|---|---|---|---']
    rows=[];curves={};finished=0;begun=0;total=0
    for m,a in JOBS+[('old50','resnet18'),('old50','transformer')]:
        d=D/m/a;ready=all((d/z).exists() for z in ['trace.npz','heads.pt','results.json','frozen.json']) and (m=='old50' or (d/'model.pt').exists())
        model=a if m=='old50' else m;arm='旧 50 轮' if m=='old50' else a
        if ready:
            curves[m,a]=verify(d)
            results=read(d/'results.json')['metrics']
            for k,v in results.items():
                rows.append(dict(model=model,arm=arm,method=k,**v))
                (old if m=='old50' else history).append(f"{model}|{arm}|{k}|{v['mean_strokes']:.4f}|{100*v['accuracy']:.3f}%|{100*v['early_correct_all']:.3f}%|{100*v['cross_rate']:.3f}%|{100*v['cross_accuracy']:.3f}%" if v['cross_accuracy'] is not None else f"{model}|{arm}|{k}|{v['mean_strokes']:.4f}|{100*v['accuracy']:.3f}%|{100*v['early_correct_all']:.3f}%|0|—")
        if m=='old50':continue
        hist=read(d/'history.json') if (d/'history.json').exists() else []
        base=a.split('_')[0];plan=summary['hist'][base]
        for j,h in enumerate(hist):
            assert h['signature']==plan[j]['sha'] and h['views']==N and h['steps']==N//BS and h['epoch']==j+1
        completed=len(hist)*int(N//BS)
        if (d/'started.json').exists():completed=max(completed,read(d/'started.json')['steps'])
        log=(d/'run.log').read_text() if (d/'run.log').exists() else ''
        for ln in log.splitlines():
            if not ln.startswith('{'):continue
            try:item=json.loads(ln)
            except ValueError:continue
            if 'step' in item and 'epoch' in item:completed=max(completed,(item['epoch']-1)*(N//BS)+item['step'])
        begun+=int(completed>0);total+=completed;finished+=int(ready)
        status='已核验' if ready else '评测中' if len(hist)==EPOCHS else '等待续训或训练中' if completed else '排队'
        if not ready and 'Traceback' in log[-1300:]:status='检查日志'
        rate=sum(w['partial'] for w in plan)/(N*EPOCHS)
        line=f"{m}|{a}|{len(hist)}|{completed}|{status}|{100*rate:.2f}%"
        if ready:
            v=results['direct'];line+=f"|{v['mean_strokes']:.4f}|{100*v['accuracy']:.3f}%|"+(f"{100*v['cross_accuracy']:.3f}%" if v['cross_accuracy'] is not None else '—')+f"|{100*v['early_correct_all']:.3f}%|{100*v['fixed3']:.3f}%|{100*v['full_accuracy']:.3f}%"
        else:line+='|—|—|—|—|—|—'
        lines.append(line)
    lines.insert(3,f'\n已开始 {begun}/20，已完成并核验 {finished}/20，累计确认至少 {total:,} 次优化更新。')
    pairs=['','## 同画配对差，左减右','',
       '按原画计算近似 95% 区间，不包含其他随机种子的波动。','',
       '对比|平均笔数差|准确率差，百分点|提前且答对差，百分点','---|---|---|---']
    def contrast(title,x,y):
        pairs.append(title+'|'+'|'.join(ci(a,b,k) for a,b,k in zip(x,y,[1,100,100])))
    for m,a in JOBS:
        if (m,a) not in curves:continue
        z=curves[m,a]
        for key in ('current','shuffled'):contrast(f'{m} {a} history − {key}',z['history'],z[key])
        ref='B_ink' if m=='resnet18' and '_' in a else 'B'
        if a!=ref and (m,ref) in curves:contrast(f'{m} {a} − {ref}',z['direct'],curves[m,ref]['direct'])
        if a=='F' and (m,'C') in curves:contrast(f'{m} F − C',z['direct'],curves[m,'C']['direct'])
        if m=='transformer' and ('resnet18',a) in curves:contrast(f'{a} 坐标 − ResNet',z['direct'],curves['resnet18',a]['direct'])
    for m,pairs2 in {
        'transformer':[('B_no_heading','B_no_both'),('B_no_number','B_no_both'),('B','B_no_number'),('B','B_no_heading')],
        'resnet18':[('B_both','B_heading'),('B_both','B_order')]}.items():
        for a,b in pairs2:
            if (m,a) in curves and (m,b) in curves:
                contrast(f'{m} {a} − {b}',curves[m,a]['direct'],curves[m,b]['direct'])
    if rows:savecsv(D/'metrics.csv',rows)
    put(D/'进度与结果.md','\n'.join(lines+history+pairs+old+['','[实验设置](../../docs/af52.md) · [队列日志](queue.log)','']))
    print(info,begun,finished,total,flush=True)
    return finished
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent))
        import l40s_exec as l
        while True:
            try:
                active=sync(l);finished=report()
                if finished==len(JOBS) or not active or '--follow' not in sys.argv:break
            except Exception:
                traceback.print_exc()
                if '--follow' not in sys.argv:raise
            time.sleep(180)
    else:report()
if __name__=='__main__':main()
