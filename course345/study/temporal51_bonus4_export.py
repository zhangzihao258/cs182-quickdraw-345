"""GPU cache adapter for course345's published fast_train and temporal51_cnn3ch.
For the existing GPU queue only. Exports clean features for training/validation, never test.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''): h.update(x)
    return h.hexdigest()

def weights(net,path):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=True)
    for key in ('net','state_dict','model'):
        if key in state and isinstance(state[key],dict):
            state=state[key]; break
    net.load_state_dict(state,strict=True)
    return net.eval()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split',required=True,choices=['train','val'])
    ap.add_argument('--vision',type=Path,required=True)
    ap.add_argument('--scope',choices=['trn','all'],default='all')
    ap.add_argument('--adapter',choices=['gray128','temp3ch'],required=True)
    ap.add_argument('--recipe',required=True,help='Exact checked backbone recipes. Never guess G+A.')
    ap.add_argument('--verified-track-a',action='store_true',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    import torch
    from study.fast_train import Data,model
    out=args.out
    if out.exists(): raise FileExistsError(out)
    meta=dict(track='A',split=args.split,adapter=args.adapter,recipe=args.recipe,
              vision_sha256=sha(args.vision),layout='flat-all' if args.scope=='all' else 'dense3',
              views='clean, fixed backbone',complete=False)
    torch.backends.cudnn.benchmark=False
    if args.adapter=='gray128':
        vis=weights(model('resnet18',128),args.vision)
        data=Data(args.split,False,128)
        ids,n,y=data.ids,data.n,data.y
    else:
        from study.temporal51_cnn3ch import build_resnet18_3ch,load_split_points,Temporal3ChDataset
        vis=weights(build_resnet18_3ch(),args.vision)
        ids,xy,sizes,n,starts,ptr,y=load_split_points(args.split)
    if len(y)!=(483000 if args.split=='train' else 103500) or len(np.unique(ids))!=len(y):
        raise ValueError('check official split and IDs')
    lengths=n if args.scope=='all' else np.minimum(n,3)
    row=np.repeat(np.arange(len(n)),lengths)
    t=np.arange(len(row))-(lengths.cumsum()-lengths)[row]
    lin=[m for m in vis.modules() if isinstance(m,torch.nn.Linear)][-1]
    if (lin.in_features,lin.out_features)!=(512,345): raise ValueError('unsupported visual head')
    out.mkdir(parents=True)
    mf=out/'manifest.json'; mf.write_text(json.dumps(meta,indent=2))
    np.savez(out/'index.npz',y=y,n=n,ids=ids)
    def cache(k,w):
        shape=(len(row),w) if args.scope=='all' else (len(y),3,w)
        return np.lib.format.open_memmap(out/(k+'.npy'),mode='w+',dtype='float16',shape=shape)
    z=cache('z',512); v=cache('v',345)
    buf=[]
    handle=lin.register_forward_pre_hook(lambda layer,inputs:buf.append(inputs[0].detach()))
    def pixels():
        if args.adapter=='gray128':
            for i in range(0,len(row),args.batch):
                ix=slice(i,i+args.batch)
                yield data.make(row[ix],t[ix]+1,False,False)[0]
        else:
            ds=Temporal3ChDataset(xy,sizes,starts,ptr,y,row,t+1,augment=False)
            for imgs,_ in torch.utils.data.DataLoader(ds,batch_size=args.batch,shuffle=False,
                                                    pin_memory=True,num_workers=args.workers):
                yield imgs.to('cuda',non_blocking=True).float().div_(255.).contiguous(memory_format=torch.channels_last)
    pos=0
    with torch.inference_mode():
        for imgs in pixels():
            scores=vis(imgs)
            if len(buf)!=1: raise ValueError('unexpected backbone hook count')
            hidden=buf.pop()
            if pos==0: torch.testing.assert_close(torch.nn.functional.linear(hidden,lin.weight,lin.bias),scores)
            ix=slice(pos,pos+len(scores)); pos+=len(scores)
            dest=ix if args.scope=='all' else (row[ix],t[ix])
            z[dest]=hidden.cpu().float().numpy()
            v[dest]=scores.cpu().float().numpy()
    handle.remove()
    if pos!=len(row): raise ValueError('incomplete vision output')
    v.flush(); z.flush(); del vis,v,z
    meta.update(complete=True,n_drawings=len(n),actual_prefixes=len(row))
    mf.write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__': main()
