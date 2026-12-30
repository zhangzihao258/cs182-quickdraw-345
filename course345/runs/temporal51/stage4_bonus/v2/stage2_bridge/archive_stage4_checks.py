import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from study import temporal51_baseline_stage4 as s


class ExportChecks(unittest.TestCase):
    def test_pinned_request_and_index(self):
        d=Path("runs/temporal51/stage4_bonus/v2")
        self.assertEqual(s.sha(d/"gpu_requests.json"),s.REQ)
        self.assertEqual(s.sha(d/"stage2_handoff.zip"),s.ZIP)
        (job,)=json.loads((d/"gpu_requests.json").read_bytes())["requests"]
        cfg=job["config"]
        self.assertEqual(s.q.t.token(cfg),job["config_sha256"])
        self.assertEqual(cfg["vision_sha256"],s.WEIGHT)
        self.assertGreater(s.reserve("train",cfg),5.)
        a=np.arange(3,dtype=np.int64)
        y=np.zeros(3,dtype=np.int64)
        n=np.array([2,4,1])
        small={"indices":{"val":{"drawings":3,"prefixes":7,"index_sha256":s.index_hash(a,y,n)}}}
        s.check_index("val",(a,y,n),small)
        for split,ids in (("test",a),("val",a[::-1]),("val",y)):
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                s.check_index(split,(ids,y,n),small)

    def test_capacity_and_unrecognized_work(self):
        cfg={"indices":{"val":{"prefixes":10,"drawings":5}}}
        with patch.object(s.q,"blockers",return_value=["paper_bench/run.lock"]), \
                patch.object(s.Path,"glob",return_value=[]), \
                patch.object(s.subprocess,"check_output",side_effect=["12345\n","17999\n"]):
            reasons=s.blockers("val",cfg)
        self.assertTrue(any("unknown GPU" in r for r in reasons))
        self.assertIn("paper_bench/run.lock",reasons)
        self.assertTrue(any("17999" in r for r in reasons))

    def test_only_publish_verified_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            ids=np.arange(2)
            y=np.zeros(2,dtype=int)
            n=np.array([1,3])
            np.savez(d/"index.npz",ids=ids,y=y,n=n)
            cfg=dict(adapter="gray128",layout="flat-all",recipe="demo",vision_sha256=s.WEIGHT)
            m=dict(**cfg,complete=True,track="A",split="val",actual_prefixes=4,n_drawings=2)
            (d/"manifest.json").write_text(json.dumps(m))
            cfg["indices"]={"val":dict(drawings=2,prefixes=4,index_sha256=s.index_hash(ids,y,n))}
            np.save(d/"z.npy",np.zeros((4,512),np.float16))
            np.save(d/"v.npy",np.zeros((4,345),np.float16))
            self.assertEqual(set(s.audit(d,"val",cfg)),{"index.npz","manifest.json","z.npy","v.npy"})
            np.save(d/"v.npy",np.full((4,345),np.inf,np.float16))
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                s.audit(d,"val",cfg)
