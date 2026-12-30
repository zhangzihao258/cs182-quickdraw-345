"""Single audited task-4 inference request. Entrypoint and files are allowlisted."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np
from study import temporal51_baseline_queue as q

D = q.ROOT / "runs/temporal51/stage4_bonus/v2"
MODEL = q.ROOT / "long50/runs/resnet18/model.pt"
REQ = "35db911301363949878ac269a4f0526c327fa28d6e6fc682c588b0be5ee0c401"
ZIP = "930e3ec00ed0ad8ef338ce91d8bbd99440666db8929c1ca14f453f9b379b232d"
WEIGHT = "ccfbe08317b41b4acd48be4f352b2219405eaded27ca138932b1c89368bc3f0a"
TASK = "stage4-trackA-gray128-long50-flat-all-v2"
SRC = D / ("checked_" + ZIP[:12])
ORDER = ("val","train")
require = q.t.require
sha = q.t.sha


def index_hash(ids,y,n):
    h = hashlib.sha256()
    for a in (ids,y,n):
        h.update(np.asarray(a,dtype="<i8").tobytes())
    return h.hexdigest()


def check_index(split, arrays, cfg):
    require(split in ORDER, "Unexpected split")
    ids,y,n = arrays
    expected = cfg["indices"][split]
    count = expected["drawings"]
    require(len(ids)==count==len(np.unique(ids)) and n.shape==y.shape==ids.shape==(count,)
            and n.min()>0 and int(n.sum())==expected["prefixes"]
            and index_hash(ids,y,n)==expected["index_sha256"], "Index mismatch: "+split)


def preflight():
    require(q.OUT.resolve()==q.ROOT/q.OUT and D.resolve()==D, "Wrong location")
    req,archive = D/"gpu_requests.json",D/"stage2_handoff.zip"
    require(sha(req)==REQ and sha(archive)==ZIP and sha(MODEL)==WEIGHT, "Changed handoff")
    job, = q.t.read(req)["requests"]
    cfg = job["config"]
    require(job["task_id"]==TASK and job["owner"]=="stage2_baseline"
            and job["weights"]==cfg["vision_sha256"]==WEIGHT and cfg["batch"]==128
            and cfg["adapter"]=="gray128" and cfg["scope"]=="all" and cfg["layout"]=="flat-all"
            and q.t.token(cfg)==job["config_sha256"] and q.t.token(job["files"])==job["code_sha256"],
            "Changed config")
    meta=q.t.read(q.OUT/"data/manifest.json")
    require(meta["split_sha256"]==job["split_sha256"] and meta["archive_sha256"]==job["data_sha256"]
            and meta["labels_sha256"]==cfg["labels_sha256"],"Wrong course data")
    files={"study/"+k:v for k,v in job["files"].items()}
    require(set(files)=={"study/"+k+".py" for k in ("temporal51_bonus4_export","vision_fast",
            "seq_fast","fast_train")}, "Unknown source")
    files["study/__init__.py"]=hashlib.sha256(b"").hexdigest()
    rel=str(D.relative_to(q.ROOT))+"/"
    with zipfile.ZipFile(archive) as z:
        expected=set(files)|{rel+k for k in ("benchmark.json","gpu_requests.json","handoff.json")}
        require(set(z.namelist())==expected and len(z.namelist())==len(expected) and
                z.read(rel+"gpu_requests.json")==req.read_bytes(), "Unexpected bundle")
        for name,h in files.items():
            b=z.read(name)
            target=SRC/name
            require(hashlib.sha256(b).hexdigest()==h and target.resolve()==target,"Unsafe source")
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                with target.open("xb") as f:
                    f.write(b)
            require(sha(target)==h,"Modified export code")
    root=q.ROOT/"fastdata"
    link=SRC/"fastdata"
    if not link.exists():
        link.symlink_to(root,target_is_directory=True)
    require(link.resolve()==root.resolve(), "Wrong data cache")
    require(hashlib.sha256("\n".join(q.t.read(root/"labels.json")).encode()).hexdigest()
            ==cfg["labels_sha256"], "Labels differ")
    keys=[]
    for s in ORDER:
        ids,n=[],[]
        for i in range(345):
            with np.load(root/s/f"{i:03}.npz",allow_pickle=False) as z:
                ids.append(z["ids"])
                n.append(z["n"])
        y=np.repeat(np.arange(345),[len(a) for a in ids])
        keys.append(np.concatenate(ids))
        check_index(s,(keys[-1],y,np.concatenate(n)),cfg)
        require((root/(s+".gray128")).stat().st_size==cfg["indices"][s]["prefixes"]*16384,
                "Wrong raster size")
    require(not np.intersect1d(*keys).size,"Overlapping IDs")
    return job


def reserve(split,cfg):
    x=cfg["indices"][split]
    return 1.25+(x["prefixes"]*1714+x["drawings"]*24)/2**30


def verify_members():
    from study import temporal51_baseline_extra_queue as ext
    jobs=ext.priority.validate()
    require(jobs[2]["id"]=="tiny_5511" and ext.e.t.token(ext.e.plan())==ext.EXPECTED,
            "Changed participant configuration")
    tiny=q.t.identity("tiny",5511,100)
    tf=q.OUT/"runs"/("tiny_5511_"+q.t.token(tiny)[:16])/"job.json"
    require(q.t.read(tf)["spec"]==tiny, "Unexpected Tiny identity")
    rf=ext.e.directory("r18gray")/"job.json"
    require(q.t.read(rf)["job"]==ext.e.spec("r18gray",100),"Unexpected gray ResNet identity")


def blockers(split,cfg):
    original=q.blockers(reserve(split,cfg))
    reasons=[]
    known=set()
    allow={"68225":[b"study.temporal51_baseline_queue",b"--child",b"2",b"--workers",b"8"],
           "83555":[b"study.temporal51_baseline_extra",b"r18gray",b"--workers",b"5"]}
    allowed_device={"68225":"1363002","83555":"1489580"}
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args=p.read_bytes().split(bytes([0]))
            if not any(a in args for a in (b"study.temporal51_baseline_queue",b"study.temporal51_baseline_extra",
                                            b"study.temporal51_bonus4_export")):
                continue
            pid=p.parent.name
            if pid=="83553" and args[0].endswith(b"flock") and args[1]==b"-n" and Path(os.fsdecode(args[2])).resolve()==(q.OUT/"extra/extension.lock").resolve() and args[6:-1]==allow["83555"] and (p.parent/"cwd").resolve()==Path.cwd():
                continue
            parent=(p.parent/"stat").read_text().rsplit(")",1)[1].split()[1]
            key=pid if pid in allow else parent
            if key in allow and (p.parent/"cwd").resolve()==Path.cwd() and args[3:-1]==allow[key]:
                if key==pid:
                    known.add(allowed_device[key])
                continue
            reasons.append("unrecognized training or export: "+pid)
        except (OSError,IndexError):
            continue
    active=set(subprocess.check_output(["nvidia-smi","--query-compute-apps=pid",
        "--format=csv,noheader,nounits"],text=True,timeout=20).strip().splitlines())
    free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],text=True,timeout=20).strip())
    if active-known:
        reasons.append("unknown GPU processes: "+str(sorted(active-known)))
    if free<18000:
        reasons.append("GPU free %d MiB"%free)
    for r in original:
        if r.startswith("gpu:") and known and active==known:
            continue
        reasons.append(r)
    return reasons


def audit(folder,s,cfg):
    m=q.t.read(folder/"manifest.json")
    require(m["complete"] and m["split"]==s and m["track"]=="A" and
            m["actual_prefixes"]==cfg["indices"][s]["prefixes"] and
            m["n_drawings"]==cfg["indices"][s]["drawings"] and
            all(m[k]==cfg[k] for k in ("layout","adapter","recipe","vision_sha256")),"Bad manifest")
    with np.load(folder/"index.npz",allow_pickle=False) as f:
        check_index(s,[f[k] for k in ("ids","y","n")],cfg)
    for name,width in (("z",512),("v",345)):
        a=np.load(folder/(name+".npy"),mmap_mode="r",allow_pickle=False)
        require(a.dtype==np.float16 and a.shape==(m["actual_prefixes"],width) and
                all(np.isfinite(a[i:i+8192]).all() for i in range(0,len(a),8192)),"Invalid features")
    return {k:sha(folder/k) for k in ("manifest.json","index.npz","z.npy","v.npy")}


def write(state,**kwargs):
    rec=dict(task_id=TASK,owner="stage2_baseline",updated_at=q.now(),status=state,
             pid=os.getpid(),request_sha256=REQ,zip_sha256=ZIP,weight_sha256=WEIGHT,
             free_GiB=round(shutil.disk_usage(D).free/2**30,3),order=list(ORDER),
             policy="priority_parallel_now",requires_complete=[],index_verified=True,
             can_share_with=["tiny_5511","r18gray_5511"],
             gpu_free_min_MiB=18000,base_required=False,
             runner_sha256=sha(__file__),**kwargs)
    q.t.save(D/"stage2_receipt.json",rec)
    print(json.dumps(rec),flush=True)


def run():
    import fcntl
    with (D/"stage2.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job=preflight()
        cfg=job["config"]
        done={}
        for s in ORDER:
            target=D/s
            part=D/(s+".inprogress")
            stamp=D/(s+".verified.json")
            if stamp.exists():
                done[s]=q.t.read(stamp)
                require(done[s]["request"]==REQ,"Unrecognized output")
                if target.exists():
                    require(audit(target,s,cfg)==done[s]["sha256"],"Changed output")
                continue
            if not target.exists():
                require(not part.exists(),"Inspect incomplete export before retry")
                while True:
                    reasons=blockers(s,cfg)
                    if not reasons:
                        try:
                            with q.exclusive():
                                require(preflight()==job, "Changed request")
                                verify_members()
                                for attempt in range(3):
                                    if attempt:
                                        time.sleep(3)
                                    reasons=blockers(s,cfg)
                                    if reasons:
                                        break
                                if not reasons:
                                    write("running_inference",split=s,verified=done)
                                    cmd=[sys.executable,"-Bu","-m","study.temporal51_bonus4_export",
                                         "--split",s,"--vision",str(MODEL),"--scope","all","--adapter",
                                         "gray128","--recipe",cfg["recipe"],"--verified-track-a",
                                         "--batch","128","--out",str(part)]
                                    env=dict(os.environ,NVIDIA_TF32_OVERRIDE="0")
                                    env.pop("PYTHONPATH",None)
                                    subprocess.run(cmd,cwd=SRC,env=env,check=True)
                                    break
                        except BlockingIOError:
                            reasons=["stage2 lock busy"]
                    write("queued_waiting_for_capacity",split=s,verified=done,blockers=reasons,
                          minimum_free_GiB=reserve(s,cfg))
                    time.sleep(60)
            hashes=audit(target if target.exists() else part,s,cfg)
            if not target.exists():
                part.rename(target)
            done[s]=dict(request=REQ,sha256=hashes)
            q.t.save(stamp,done[s])
            write("split_verified",split=s,verified=done)
        write("complete",verified=done)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if args.run:
        try:
            run()
        except BlockingIOError:
            raise
        except Exception as error:
            write("failed",reason=str(error))
            raise
    else:
        cfg=preflight()["config"]
        verify_members()
        print("Preflight verified",cfg["indices"],blockers("val",cfg))
