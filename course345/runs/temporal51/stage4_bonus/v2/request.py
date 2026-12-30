"""Make a data-only handoff for stage 2. No queue edits or GPU operations."""
from prepare import *
import zipfile
def tag(x):
    return digest(json.dumps(x,sort_keys=True,allow_nan=False).encode())
def index_hash(ids,y,n):
    return digest(b''.join(np.asarray(k,dtype='<i8').tobytes() for k in (ids,y,n)))
def indices():
    b=read(B/'manifest.json')
    out={}
    for split,parts in [('train',['train']),('val',['tune','cal','confirm'])]:
        arr=[]
        for part in parts:
            with np.load(B/(part+'.npz')) as z:
                fields=[z[k] for k in ('key','label','n')]
                assert digest(('\n'.join(map(str,fields[0]))+'\n').encode())==b['groups'][part]['id_sha256']
                arr.append(fields)
        ids,y,n=map(np.concatenate,zip(*arr))
        j=np.lexsort((ids.astype(str),y))
        out[split]=dict(drawings=len(n),prefixes=int(n.sum()),index_sha256=index_hash(ids[j],y[j],n[j]))
    return out
if __name__=='__main__':
    assert __debug__
    r=read(D/'roles_audit.json')
    assert read(D/'benchmark.json')['top1_matches']==48
    assert sha(W)==HASH
    idx=indices()
    assert [idx[s]['prefixes'] for s in ['train','val']]==[2393367,513035]
    files={name:sha(Path('study')/name) for name in ['temporal51_bonus4_export.py','vision_fast.py','fast_train.py','seq_fast.py']}
    cfg=dict(adapter='gray128',scope='all',layout='flat-all',indices=idx,labels_sha256=r['labels'],
        recipe='long50_gray128_G_only_seed42_epoch50',track='A',initialization='course scratch, base16 64px -> 50 epochs 128px',
        augmentation='pixel affine only, NOT final_abc G+A or Combo',prefix_sampling='40% full, otherwise uniform 1..n',
        input='visible bbox, gray /255 duplicated, order=False, no additional augmentation',
        checkpoint='long50/runs/resnet18/model.pt',vision_sha256=HASH,external_pretraining=False,
        export='FP32 forward, FP16 z[sum(n),512] and v[sum(n),345], no softmax',
        batch=128,verified_track_a=True,output_root='runs/temporal51/stage4_bonus/v2',
        exclusions='No test, no fitting, no Coord, no extra dense3. Full validation cache only. Roles restricted downstream.',
        preflight='Verify index and model hashes before export. Check first batch vs frozen model. Check free disk before each split.')
    size=sum(i['prefixes'] for i in idx.values())*1714
    q=dict(task_id='stage4-trackA-gray128-long50-flat-all-v2',priority='after approved stage2 jobs',owner='stage2_baseline',
        track='A',status='requested',action='export_missing_frozen_visual_prefixes_only',
        files=files,code_sha256=tag(files),config=cfg,config_sha256=tag(cfg),data_sha256=r['archive'],
        split_sha256=r['split'],weights=HASH,resources=dict(gpu='L40S via stage2 only',feature_bytes=size,
          estimated_disk_GiB=round((size+586500*24)/2**30,3),stream_one_split_at_a_time_if_needed=True),
        entrypoint='study.temporal51_bonus4_export (stage2 review and scheduling required)',
        outputs=[s+'/'+n for s in ('val','train') for n in ('manifest.json','index.npz','z.npy','v.npy')],
        receipt='runs/temporal51/stage2_baseline/gpu_receipts.json')
    doc=dict(version=1,requests=[q])
    save('gpu_requests.json',doc)
    save('handoff.json',dict(request_tag=tag(doc),auto_dispatch=False,stage2_review_required=True))
    with zipfile.ZipFile(D/'stage2_handoff.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for k,h in files.items():
            z.write('study/'+k)
        z.writestr('study/__init__.py','')
        for k in ['gpu_requests.json','handoff.json','benchmark.json']:
            z.write(D/k,'runs/temporal51/stage4_bonus/v2/'+k)
    print(idx,tag(doc),q['resources'])
