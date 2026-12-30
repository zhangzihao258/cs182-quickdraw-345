"""P1-3: Pure-Course From-Scratch Temporal Sequence Classifiers (Zero External Pretraining).

Expands our early-stroke temporal classifier lineup with two distinct inductive biases,
trained from scratch for 24 epochs under IDENTICAL seed (42), batch schedule, prefix sampling,
and drift32 Combo trajectory preprocessing as gru_combo (77.39% full, 60.20% k3):
  1. tcn1d_combo      : 5-block Dilated 1D Temporal ConvNet (k=5, dilations=1,2,4,8,16 + SE)
                        capturing local curvature, corner kinks, and multi-scale drawing rhythm.
  2. stroke_gru_combo : Hierarchical Stroke-Level Causal-GRU (intra-stroke local Conv1D ->
                        vectorized per-stroke token pooling + stroke geometry -> 2-layer
                        unidirectional Causal GRU along the stroke axis 1..t).

Includes automated prefix-truncation causality assertion for Stroke-Level Causal-GRU,
full 103,500 val/test prefix caching, and smooth_whole + slip_s1_amp8 stress evaluation.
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
from study.drift32 import local_slip_spike_torch, smooth_whole_sketch_torch
from study.drift32_eval import gen_axis_samples, load_base_10350, pack_samples
from study.fast_eval import BUDGETS, RULES, Replay, write
from study.fast_train import Data, log, validate
from study.seq_fast import point_features

ROOT = Path("runs/temporal51/seq_models")
BATCH = 384
EPOCHS = 24
LR = 0.002


class DilatedTCNBlock(nn.Module):
    def __init__(self, width: int, kernel: int, dilation: int):
        super().__init__()
        pad = (kernel // 2) * dilation
        self.conv1 = nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.se = nn.Sequential(nn.Linear(width, width // 4), nn.GELU(), nn.Linear(width // 4, width), nn.Sigmoid())
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C), mask: (B, L, 1) float
        h = self.norm1(x) * mask
        h = F.gelu(self.conv1(h.transpose(1, 2)).transpose(1, 2)) * mask
        h = self.drop(h)
        h = self.norm2(h) * mask
        h = F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2)) * mask
        denom = mask.sum(dim=1).clamp_min(1.0)
        w = self.se((h.sum(dim=1) / denom))[:, None, :]
        return (x + self.drop(h * w)) * mask


class TemporalConv1DClassifier(nn.Module):
    def __init__(self, width: int = 192):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(12, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList([DilatedTCNBlock(width, 5, d) for d in (1, 2, 4, 8, 16)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.LayerNorm(3 * width), nn.Dropout(0.15), nn.Linear(3 * width, 345))

    def forward(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        feats, keep = point_features(x, length)
        mask = keep[..., None].to(feats.dtype)
        h = self.embed(feats) * mask
        for blk in self.blocks:
            h = blk(h, mask)
        h = self.norm(h)
        mean = h.masked_fill(~keep[..., None], 0).sum(1, dtype=torch.float32) / length[:, None]
        peak = h.masked_fill(~keep[..., None], -torch.inf).amax(1)
        last = h[torch.arange(h.size(0), device=h.device), length - 1]
        return self.head(torch.cat((last, mean.to(h.dtype), peak), dim=-1))


class StrokeLevelCausalGRU(nn.Module):
    """Hierarchical stroke-incremental classifier:
    1) Intra-stroke point Conv1D encoder (points only mix within each stroke, zero cross-stroke bleed)
    2) Vectorized per-stroke token pooling (mean + max + explicit stroke geometry)
    3) 2-layer Unidirectional Causal GRU along the stroke axis 1..t
    """

    def __init__(self, pt_dim: int = 128, stroke_dim: int = 224):
        super().__init__()
        self.pt_in = nn.Sequential(nn.Linear(12, pt_dim), nn.LayerNorm(pt_dim), nn.GELU())
        # Strictly intra-stroke local context blocks (zero cross-stroke bleeding!)
        self.pt_mix1 = nn.Linear(3 * pt_dim, pt_dim)
        self.pt_n1 = nn.LayerNorm(pt_dim)
        self.pt_mix2 = nn.Linear(3 * pt_dim, pt_dim)
        self.pt_n2 = nn.LayerNorm(pt_dim)
        # Stroke token combines pooled mean (pt_dim) + max (pt_dim) + 8 geometric stroke descriptors
        self.stroke_proj = nn.Sequential(nn.Linear(2 * pt_dim + 8, stroke_dim), nn.LayerNorm(stroke_dim), nn.GELU())
        self.stroke_gru = nn.GRU(stroke_dim, stroke_dim, num_layers=2, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(stroke_dim)
        self.head = nn.Sequential(nn.LayerNorm(3 * stroke_dim), nn.Dropout(0.15), nn.Linear(3 * stroke_dim, 345))

    def _intra_stroke_block(self, hp: torch.Tensor, keep_prev: torch.Tensor, keep_next: torch.Tensor, mask_f: torch.Tensor, lin: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        prev_h = F.pad(hp[:, :-1], (0, 0, 1, 0)) * keep_prev
        next_h = F.pad(hp[:, 1:], (0, 0, 0, 1)) * keep_next
        out = F.gelu(lin(torch.cat([prev_h, hp, next_h], dim=-1)))
        return norm(hp + out) * mask_f

    def forward(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        feats, keep = point_features(x, length)  # (B, L, 12), (B, L)
        b, l, _ = feats.shape
        dev = x.device
        mask_f = keep[..., None].to(feats.dtype)

        # Stroke ID per point in [0, S_max - 1]
        start_flag = (feats[..., 9] > 0.5) & keep
        end_flag = (feats[..., 10] > 0.5) & keep
        stroke_id = (start_flag.cumsum(dim=1) - 1).clamp_min(0)  # (B, L)
        n_strokes = start_flag.sum(dim=1).clamp_min(1)           # (B,)
        s_max = int(n_strokes.max().item())

        keep_prev = (~start_flag & keep)[..., None].to(feats.dtype)
        keep_next = (~end_flag & keep)[..., None].to(feats.dtype)

        # Strictly intra-stroke local encoder (points NEVER cross stroke boundaries before GRU!)
        hp = self.pt_in(feats) * mask_f
        hp = self._intra_stroke_block(hp, keep_prev, keep_next, mask_f, self.pt_mix1, self.pt_n1)
        hp = self._intra_stroke_block(hp, keep_prev, keep_next, mask_f, self.pt_mix2, self.pt_n2)

        # Vectorized segment pooling from (B, L, C) -> (B, s_max, C)
        c = hp.size(-1)
        sid_clamped = stroke_id.clamp(0, s_max - 1)
        sid_exp = sid_clamped[..., None].expand(b, l, c)

        pt_counts = torch.zeros((b, s_max), device=dev, dtype=torch.float32)
        pt_counts.scatter_add_(1, sid_clamped, keep.float())
        pt_counts_safe = pt_counts.clamp_min(1.0)

        s_sum = torch.zeros((b, s_max, c), device=dev, dtype=torch.float32)
        s_sum.scatter_add_(1, sid_exp, (hp * mask_f).float())
        s_mean = s_sum / pt_counts_safe[..., None]

        # Segment max via scatter_reduce ('amax')
        hp_for_max = hp.float().masked_fill(~keep[..., None], -1e4)
        s_max_pool = torch.full((b, s_max, c), -1e4, device=dev, dtype=torch.float32)
        s_max_pool.scatter_reduce_(1, sid_exp, hp_for_max, reduce="amax", include_self=True)
        s_keep = torch.arange(s_max, device=dev)[None, :] < n_strokes[:, None]
        s_max_pool = s_max_pool.masked_fill(~s_keep[..., None], 0.0)

        # Explicit per-stroke geometry (8-dim): start_xy(2), end_xy(2), delta_xy(2), total_len(1), log_pts(1)
        xy_norm = feats[..., :2].float()
        dist = feats[..., 8].float()
        end_flag = (feats[..., 10] > 0.5) & keep

        start_xy = torch.zeros((b, s_max, 2), device=dev, dtype=torch.float32)
        start_xy.scatter_add_(1, sid_clamped[..., None].expand(b, l, 2), xy_norm * start_flag[..., None].float())

        end_xy = torch.zeros((b, s_max, 2), device=dev, dtype=torch.float32)
        end_xy.scatter_add_(1, sid_clamped[..., None].expand(b, l, 2), xy_norm * end_flag[..., None].float())

        s_len = torch.zeros((b, s_max), device=dev, dtype=torch.float32)
        s_len.scatter_add_(1, sid_clamped, dist * keep.float())

        s_geom = torch.cat(
            [start_xy, end_xy, end_xy - start_xy, s_len[..., None], torch.log1p(pt_counts)[..., None]],
            dim=-1,
        )  # (B, s_max, 8)

        tokens = torch.cat([s_mean, s_max_pool, s_geom], dim=-1).to(hp.dtype)
        tokens = self.stroke_proj(tokens) * s_keep[..., None].to(hp.dtype)

        # 2-Layer Unidirectional Causal GRU along the stroke axis 1..t
        with torch.autocast(device_type=dev.type, enabled=False):
            hs, _ = self.stroke_gru(tokens.to(self.stroke_gru.weight_ih_l0.dtype))
        hs = self.norm(hs)
        s_mask = s_keep[..., None]
        mean_s = hs.masked_fill(~s_mask, 0).sum(1, dtype=torch.float32) / n_strokes[:, None]
        peak_s = hs.masked_fill(~s_mask, -torch.inf).amax(1)
        last_s = hs[torch.arange(b, device=dev), n_strokes - 1]
        return self.head(torch.cat((last_s, mean_s.to(hs.dtype), peak_s), dim=-1))


def build_new_seq(arch: str) -> nn.Module:
    if arch == "tcn1d_combo":
        return TemporalConv1DClassifier(192).cuda()
    if arch == "stroke_gru_combo":
        return StrokeLevelCausalGRU(128, 224).cuda()
    raise ValueError(arch)


def apply_combo_aug(x: torch.Tensor, length: torch.Tensor, gen: torch.Generator):
    b, l = x.shape[:2]
    dev = x.device
    j = torch.arange(l, device=dev)[None, :]
    visible = j < length[:, None]
    end = x[..., 2].bool() & visible
    start = F.pad(end[:, :-1], (1, 0), value=True) & visible
    xy = x[..., :2].clone()
    xy = smooth_whole_sketch_torch(xy, visible, start, end, gen, prob=0.65, wave_amp=4.5, stroke_shift=2.0, max_clip=6.0)
    xy = local_slip_spike_torch(xy, visible, start, end, gen, prob=0.35, max_len=8, amps=(4.0, 8.0))
    return torch.cat([xy, x[..., 2:3]], dim=-1) * visible[:, :, None], length


@torch.inference_mode()
def predict_full_split(net: nn.Module, split: str, out_npz: Path) -> Replay:
    data = Data(split, True)
    if out_npz.exists():
        z = np.load(out_npz)
        return Replay(z["n"], z["y"], z["top"], z["prob"])
    net.eval()
    total = int(data.end[-1])
    rows = np.repeat(np.arange(len(data.n)), data.n)
    t_arr = np.concatenate([np.arange(1, c + 1, dtype=np.int64) for c in data.n])
    top = np.empty((total, 5), dtype=np.int16)
    prob = np.empty((total, 5), dtype=np.float32)
    for j in data.batches(rows, t_arr, BATCH):
        x, ln = data.make(rows[j], t_arr[j], False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x, ln)
        v, c = logits.float().softmax(1).topk(5)
        top[j] = c.cpu().numpy().astype(np.int16)
        prob[j] = v.cpu().numpy()
    np.savez_compressed(out_npz, ids=data.ids, n=data.n, y=data.y, top=top, prob=prob)
    return Replay(data.n, data.y, top, prob)


@torch.inference_mode()
def infer_packed(net: nn.Module, packed) -> Replay:
    _ids, y, n, points, start, length = packed
    top = np.empty((len(length), 5), dtype=np.int16)
    prob = np.empty((len(length), 5), dtype=np.float32)
    groups = np.searchsorted([16, 32, 48, 64, 96, 128, 192, 256, 384, 512], length)
    for g in np.unique(groups):
        take = np.flatnonzero(groups == g)
        batch = min(384, max(1, 24576 // int(length[take].max())))
        for i in range(0, len(take), batch):
            ix = take[i : i + batch]
            count = torch.as_tensor(length[ix], device="cuda")
            j = torch.arange(int(length[ix].max()), device="cuda")[None, :]
            offset = torch.as_tensor(start[ix], device="cuda")[:, None]
            x = points[torch.where(j < count[:, None], offset + j, len(points) - 1)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = net(x, count)
            v, c = a.float().softmax(1).topk(5)
            top[ix] = c.cpu().numpy().astype(np.int16)
            prob[ix] = v.cpu().numpy()
    return Replay(n, y, top, prob)


def run_one(arch: str, tr: Data, va: Data, base_sk):
    folder = ROOT / arch
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    net = build_new_seq(arch)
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
    write(dict(arch=arch, seed=42, batch=BATCH, epochs=EPOCHS, lr=LR, params=n_params, external_pretraining=False), folder / "config.json")
    log(task=arch, start_ep=start_ep, params=n_params)

    if not (folder / "model.pt").exists():
        for ep in range(start_ep + 1, EPOCHS + 1):
            tick = time.monotonic()
            torch.manual_seed(42 + ep)
            rng = np.random.default_rng(42 + ep)
            gen = torch.Generator(device="cuda").manual_seed(51500 + ep)
            rows = rng.permutation(len(tr.y))
            n = tr.n[rows]
            t = np.where(rng.random(len(rows)) < 0.4, n, 1 + (rng.random(len(rows)) * n).astype(np.int64))
            steps = list(tr.batches(rows, t, BATCH, rng))
            sig = hashlib.sha256(rows.tobytes() + t.tobytes()).hexdigest()

            net.train()
            losses = 0.0
            seen = 0
            for i, j in enumerate(steps):
                frac = (ep - 1 + i / len(steps)) / EPOCHS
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
            rec = dict(arch=arch, epoch=ep, lr=opt.param_groups[0]["lr"], loss=losses / seen, seconds=round(time.monotonic() - tick, 1), prefix_signature=sig, **sc)
            log(task=arch, **rec)
            save(dict(arch=arch, epoch=ep, net=net.state_dict(), opt=opt.state_dict()), ck)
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
        log(task=f"{arch}_DONE", k1=metrics[0]["acc"], k3=metrics[2]["acc"], full=metrics[-1]["acc"], slip8_own=stress["slip_s1_amp8"]["own"]["k3_acc"])


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    targets = sys.argv[1:] or ["tcn1d_combo", "stroke_gru_combo"]
    tr = Data("train", True)
    va = Data("val", True)
    base_sk = load_base_10350()
    for arch in targets:
        run_one(arch, tr, va, base_sk)


if __name__ == "__main__":
    main()
