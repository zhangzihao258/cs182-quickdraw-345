"""Stage 2 local acceptance of a single V2 split. No training or remote operations."""
import argparse
from datetime import datetime
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np

D = Path("runs/temporal51/stage4_bonus/v2")
ID = "35db911301363949878ac269a4f0526c327fa28d6e6fc682c588b0be5ee0c401"
FILES = {"manifest.json","z.npy","v.npy","index.npz"}


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(4*1024*1024),b""):
            h.update(x)
    return h.hexdigest()


def check(ok):
    if not ok:
        raise ValueError("Task 4 local integrity check failed")


def receive(s,prepare=False):
    check(s in ("train","val"))
    request=D/"gpu_requests.json"
    check(sha(request)==ID)
    spec=json.loads(request.read_bytes())["requests"][0]["config"]
    cfg=spec["indices"][s]
    tmp=D/("download_"+s)
    dest=D/s
    stamp=D/(s+".verified.json")
    if prepare:
        check(not dest.exists() and not tmp.is_symlink())
        tmp.mkdir(exist_ok=True)
        check(set(p.name for p in tmp.iterdir())<=FILES and not any(p.is_symlink() for p in tmp.iterdir()))
        check(shutil.disk_usage(D).free>cfg["prefixes"]*1714+2**30)
        print("Ready",tmp.resolve())
        return
    proof=json.loads(stamp.read_bytes())
    check(proof["request"]==ID and set(proof["sha256"])==FILES)
    check(not dest.exists() and not tmp.is_symlink() and set(p.name for p in tmp.iterdir())==FILES)
    for k in FILES:
        check(not (tmp/k).is_symlink() and sha(tmp/k)==proof["sha256"][k])
    m=json.loads((tmp/"manifest.json").read_bytes())
    check(m["complete"] and m["split"]==s and m["track"]=="A" and
        all(m[k]==spec[k] for k in ("adapter","layout","recipe","vision_sha256")) and
        m["actual_prefixes"]==cfg["prefixes"] and m["n_drawings"]==cfg["drawings"])
    h=hashlib.sha256()
    with np.load(tmp/"index.npz",allow_pickle=False) as z:
        for key in ("ids","y","n"):
            a=z[key]
            check(a.shape==(cfg["drawings"],) and a.dtype.kind in "iu")
            h.update(a.astype("<i8").tobytes())
    check(h.hexdigest()==cfg["index_sha256"])
    for name,w in (("z",512),("v",345)):
        x=np.load(tmp/(name+".npy"),mmap_mode="r",allow_pickle=False)
        check(x.dtype==np.float16 and x.shape==(cfg["prefixes"],w))
        check(all(np.isfinite(x[j:j+8192]).all() for j in range(0,len(x),8192)))
        del x
    tmp.rename(dest)
    receipt=dict(split=s,local_verified=datetime.now().astimezone().isoformat(),
                 checks="files+hashes+manifest+index+shape+dtype+finite",**proof)
    (D/(s+".delivered.json")).write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(s,"verified and delivered",cfg["prefixes"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("val","train"))
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    receive(a.split,a.prepare)
