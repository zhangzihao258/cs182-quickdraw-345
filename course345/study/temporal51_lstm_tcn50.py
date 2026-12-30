"""Additional pure-course temporal sequence models (parallel on L40S, 0 external pretraining):
1. lstm_combo   : 2-Layer Unidirectional Causal LSTM coordinate classifier (24ep from scratch,
                  matched 1:1 with gru_combo, tcn1d_combo, stroke_gru_combo)
2. tcn1d_50ep   : Full 50-epoch from-scratch Flagship Dilated 1D-TCN (matched 1:1 with
                  50-epoch Coord Transformer Combo 80.73%)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from study.aug29 import checksum, save
from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.fast_eval import BUDGETS, RULES, Replay, write
from study.fast_train import Data, log, validate
from study.seq_fast import point_features
from study.temporal51_seq_models import (
    TemporalConv1DClassifier,
    apply_combo_aug,
    infer_packed,
    predict_full_split,
)

ROOT = Path("runs/temporal51/seq_models")
BATCH = 384
LR = 0.002


class CausalLSTMClassifier(nn.Module):
    def __init__(self, width: int = 192):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(12, width), nn.LayerNorm(width), nn.GELU())
        self.rnn = nn.LSTM(width, width, num_layers=2, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.LayerNorm(3 * width), nn.Dropout(0.15), nn.Linear(3 * width, 345))

    def forward(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        features, keep = point_features(x, length)
        h = self.embed(features)
        with torch.autocast(device_type=x.device.type, enabled=False):
            h, _ = self.rnn(h.to(self.rnn.weight_ih_l0.dtype))
        h = self.norm(h)
        mask = keep[..., None]
        mean = h.masked_fill(~mask, 0).sum(1, dtype=torch.float32) / length[:, None]
        peak = h.masked_fill(~mask, -torch.inf).amax(1)
        last = h[torch.arange(h.size(0), device=h.device), length - 1]
        return self.head(torch.cat((last, mean.to(h.dtype), peak), dim=-1))


def run_job(tag: str, arch: str, epochs: int, tr: Data, va: Data, base_sk):
    folder = ROOT / tag
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    net = CausalLSTMClassifier(192).cuda() if arch == "lstm" else TemporalConv1DClassifier(192).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.025, fused=True)
    ck = folder / "state.pt"
    start_ep = 0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start_ep = st["epoch"]
        del st

    n_params = sum(p.numel() for p in net.parameters())
    write(dict(tag=tag, arch=arch, seed=42, batch=BATCH, epochs=epochs, lr=LR, params=n_params, external_pretraining=False), folder / "config.json")
    log(task=tag, start_ep=start_ep, epochs=epochs, params=n_params)

    if not (folder / "model.pt").exists():
        for ep in range(start_ep + 1, epochs + 1):
            tick = time.monotonic()
            torch.manual_seed(42 + ep)
            rng = np.random.default_rng(42 + ep)
            gen = torch.Generator(device="cuda").manual_seed(52500 + ep)
            rows = rng.permutation(len(tr.y))
            n = tr.n[rows]
            t = np.where(rng.random(len(rows)) < 0.4, n, 1 + (rng.random(len(rows)) * n).astype(np.int64))
            steps = list(tr.batches(rows, t, BATCH, rng))
            sig = hashlib.sha256(rows.tobytes() + t.tobytes()).hexdigest()

            net.train()
            losses = 0.0
            seen = 0
            for i, j in enumerate(steps):
                frac = (ep - 1 + i / len(steps)) / epochs
                scale = 0.12 + 0.88 * frac / 0.08 if frac < 0.08 else 0.015 + 0.985 * (1 + math.cos(math.pi * (frac - 0.08) / 0.92)) * 0.5
                opt.param_groups[0]["lr"] = LR * scale
                x, length = tr.make(rows[j], t[j], True)
                gen.manual_seed(ep * 100000 + i)
                inp, used = apply_combo_aug(x, length, gen)
                labels = torch.as_tensor(tr.y[rows[j]], device="cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(inp, used), labels, label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                losses += float(loss.detach()) * len(j)
                seen += len(j)
            assert seen == 483000
            sc = validate(net, va, BATCH, 30, False)
            rec = dict(tag=tag, epoch=ep, lr=opt.param_groups[0]["lr"], loss=losses / seen, seconds=round(time.monotonic() - tick, 1), prefix_signature=sig, **sc)
            log(task=tag, **rec)
            save(dict(tag=tag, epoch=ep, net=net.state_dict(), opt=opt.state_dict()), ck)
            with (folder / "history.jsonl").open("a") as fp:
                fp.write(json.dumps(rec) + "\n")
        save(net.state_dict(), folder / "model.pt")

    if not (folder / "results.json").exists():
        net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        net.eval()
        val = predict_full_split(net, "val", folder / "val.npz")
        q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
        write(dict(sha256=checksum(folder / "model.pt"), thresholds=q), folder / "frozen.json")
        test = predict_full_split(net, "test", folder / "test.npz")
        metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
        policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]

        q3 = next(p["q"] for p in q if p["rule"] == "confidence" and p["k"] == 3)
        stress = {}
        for ax in ("smooth_whole", "slip_s1_amp8"):
            packed = pack_samples(gen_axis_samples(base_sk, ax))
            r = infer_packed(net, packed)
            ref = np.arange(len(r.n) // 9) * 9
            fix3 = r.fixed(3)
            sc = np.where(r.top[fix3, 0] != r.y, r.confidence[fix3], -r.confidence[fix3]).reshape(-1, 9)
            own = 1 + sc[:, 1:].argmax(1)
            c3 = r.stop("confidence", q3)
            stress[ax] = {}
            for key, which in [("clean", ref), ("random", ref + 1), ("own", ref + own)]:
                h3 = r.top[fix3, 0] == r.y
                hc = r.top[c3, 0] == r.y
                tc = c3 - r.start + 1
                harm = hc[ref] & ~hc[which] & (tc[which] < tc[ref])
                stress[ax][key] = dict(
                    k3_acc=float(h3[which].mean()),
                    full_acc=float((r.top[r.end, 0] == r.y)[which].mean()),
                    conf3_acc=float(hc[which].mean()),
                    early_wrong_rate=float(harm.sum() / max(1, int(hc[ref].sum()))),
                )
        write(dict(params=n_params, curves=metrics, policies=policies, stress=stress), folder / "results.json")
        log(task=f"{tag}_DONE", k1=metrics[0]["acc"], k3=metrics[2]["acc"], full=metrics[-1]["acc"], slip8_own=stress["slip_s1_amp8"]["own"]["k3_acc"])


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    tr = Data("train", True)
    va = Data("val", True)
    base_sk = load_base_10350()
    run_job("lstm_combo", "lstm", 24, tr, va, base_sk)
    run_job("tcn1d_50ep", "tcn", 50, tr, va, base_sk)


if __name__ == "__main__":
    main()
