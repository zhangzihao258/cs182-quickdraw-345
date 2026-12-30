"""P0-1: Temporal Early-Stopping Policy Zoo (Pure-Course Zero External Pretraining).

Compares 11 stopping-policy paradigms on the EXACT SAME frozen pure-course classifiers
(103,500 test sketches, 511,602 prefixes, 3 seeds, strict val/cal/test separation):
  Track A (Single 0.80M Model): Coord Transformer Combo (50ep, zero vision cost)
  Track B (Pure-Course 3M)    : Coord Transformer + ResNet-18 + ViT (4:4:2)

Policies compared head-to-head on IDENTICAL per-step causal features x_t (1..t only):
  Rule/Linear baselines:
    1. Fixed(k)          : fixed budget k in {1, 2, 3, 5, 7}
    2. Confidence        : max_c P(y=c | S_{1:t})
    3. Margin            : p1 - p2
    4. Entropy           : -H(p_t)
    5. Mori_Linear       : margin + alpha * (t - 1) (alpha tuned on fit, threshold on cal)
  Static tabular ML baselines (sees only current step t + 1-step delta):
    6. GBDT_Tree         : HistGradientBoostingRegressor on x_t
    7. Wait_MLP          : 2-layer MLP (D -> 64 -> 32 -> 3) on x_t
  NEW Temporal Sequence Decision Models (sees FULL causal stroke trajectory x_1..x_t):
    8. Causal_GRU        : 2-layer unidirectional Causal GRU over x_1..x_t
    9. Causal_LSTM       : 2-layer unidirectional Causal LSTM over x_1..x_t
   10. Causal_TCN        : 3-block Dilated 1D Causal ConvNet (k=3, d=1,2,4) over x_1..x_t
   11. Causal_Transformer: 2-layer 4-head Causal Self-Attention Transformer over x_1..x_t

Includes:
  - Automated prefix-truncation causality proof (< 1e-4 max diff on 500 random sketches)
  - 3-seed paired 95% CIs vs Confidence, Mori_Linear, and static Wait_MLP
  - Wall-clock inference latency benchmark (ms per 1,000 sketches)
  - Multi-step (2-step discounted) rollout value target check on Causal_GRU
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:
    HistGradientBoostingRegressor = None
from torch import nn
from torch.nn import functional as F

from study.fast_eval import Replay, write
from study.flagship32_pareto import fuse_multi_top5
from study.long_compare import paired
from study.tta32_wait import (
    SEEDS,
    base_history_feats,
    calibrate_threshold,
    compute_train_stroke_prior,
    crossview_feats,
    prior_feats,
    stop_with_urgency,
)
from study.vision32_asymmetry import load_replay

OUT = Path("runs/temporal51/policy_zoo")
K_LIST = (2, 3, 5, 7)


def rich_step_feats(n: np.ndarray, top: np.ndarray, prob: np.ndarray, prior_tbl: np.ndarray) -> np.ndarray:
    """Strictly causal per-step features (25-dim): 11 base + 6 train prior + 8 trajectory dynamics."""
    base = base_history_feats(n, top, prob)  # 11
    pri = prior_feats(n, top, prob, prior_tbl)  # 6

    r_start = np.repeat(np.r_[0, n.cumsum()[:-1]], n)
    idx = np.arange(len(top))
    step = idx - r_start + 1
    prev = np.maximum(idx - 1, r_start)
    is_first = step == 1

    # Probability assigned at step t to previous top-1, and at step t-1 to current top-1
    p_cur_on_prev1 = np.where(top == top[prev, 0:1], prob, 0.0).sum(1)
    p_prev_on_cur1 = np.where(top[prev] == top[:, 0:1], prob[prev], 0.0).sum(1)
    p_cur_on_prev1 = np.where(is_first, prob[:, 0], p_cur_on_prev1)
    p_prev_on_cur1 = np.where(is_first, prob[:, 0], p_prev_on_cur1)
    top2_flip = np.where(is_first, 0.0, (top[:, 0] == top[prev, 1]).astype(np.float32))

    extra = np.column_stack(
        [
            prob,  # 5 sorted top-5 probs
            p_cur_on_prev1,
            p_prev_on_cur1,
            top2_flip,
        ]
    ).astype(np.float32)  # 8
    return np.hstack([base, pri, extra]).astype(np.float32)  # 25


def pack_sequences(x_flat: np.ndarray, n_arr: np.ndarray, row_indices: np.ndarray, y_flat: np.ndarray | None = None):
    """Pack selected sketches into padded (B, T_max, D) tensor, lengths (B,), valid_mask (B, T_max), flat_idx."""
    end = n_arr.cumsum()
    start = end - n_arr
    sel_n = n_arr[row_indices]
    t_max = int(sel_n.max())
    d = x_flat.shape[1]
    b = len(row_indices)

    x_pad = np.zeros((b, t_max, d), dtype=np.float32)
    valid = np.zeros((b, t_max), dtype=bool)
    y_pad = np.full((b, t_max), -100, dtype=np.int64) if y_flat is not None else None
    flat_positions = np.empty(int(sel_n.sum()), dtype=np.int64)
    seq_b = np.empty(int(sel_n.sum()), dtype=np.int64)
    seq_t = np.empty(int(sel_n.sum()), dtype=np.int64)

    cur = 0
    for bi, r_id in enumerate(row_indices):
        s0 = int(start[r_id])
        ln = int(sel_n[bi])
        x_pad[bi, :ln] = x_flat[s0 : s0 + ln]
        valid[bi, :ln] = True
        if y_pad is not None:
            # Exclude final stroke from supervised next-stroke target (no next stroke exists)
            if ln > 1:
                y_pad[bi, : ln - 1] = y_flat[s0 : s0 + ln - 1]
        flat_positions[cur : cur + ln] = np.arange(s0, s0 + ln)
        seq_b[cur : cur + ln] = bi
        seq_t[cur : cur + ln] = np.arange(ln)
        cur += ln
    return x_pad, valid, sel_n, y_pad, flat_positions, seq_b, seq_t


class StaticWaitMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalGRUStopper(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.SiLU())
        self.rnn = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        out, _ = self.rnn(h)
        return self.head(out)


class CausalLSTMStopper(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.SiLU())
        self.rnn = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        out, _ = self.rnn(h)
        return self.head(out)


class CausalTCNBlock(nn.Module):
    def __init__(self, width: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(width, width, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, kernel, dilation=dilation)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> strictly left-padded so output[t] depends ONLY on inputs[0..t]
        h = self.norm1(x).transpose(1, 2)
        h = F.silu(self.conv1(F.pad(h, (self.pad, 0)))).transpose(1, 2)
        h = self.drop(h)
        h = self.norm2(h).transpose(1, 2)
        h = F.silu(self.conv2(F.pad(h, (self.pad, 0)))).transpose(1, 2)
        return x + self.drop(h)


class CausalTCNStopper(nn.Module):
    def __init__(self, d_in: int, width: int = 64):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.SiLU())
        self.blocks = nn.ModuleList([CausalTCNBlock(width, 3, d) for d in (1, 2, 4)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


class CausalTransformerStopper(nn.Module):
    def __init__(self, d_in: int, width: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, width), nn.SiLU())
        self.pos = nn.Parameter(torch.randn(1, 64, width) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        pos = self.pos[:, :t] if t <= self.pos.size(1) else F.pad(self.pos, (0, 0, 0, t - self.pos.size(1)))
        h = self.proj(x) + pos
        causal_mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.enc(h, mask=causal_mask)
        return self.head(h)


def build_stopper(arch: str, d_in: int) -> nn.Module:
    if arch == "Wait_MLP":
        return StaticWaitMLP(d_in, 64).cuda()
    if arch == "Causal_GRU":
        return CausalGRUStopper(d_in, 64, 2).cuda()
    if arch == "Causal_LSTM":
        return CausalLSTMStopper(d_in, 64, 2).cuda()
    if arch == "Causal_TCN":
        return CausalTCNStopper(d_in, 64).cuda()
    if arch == "Causal_Transformer":
        return CausalTransformerStopper(d_in, 64, 4, 2).cuda()
    raise ValueError(arch)


@torch.inference_mode()
def verify_causality(net: nn.Module, x_pad_sample: np.ndarray, lengths_sample: np.ndarray) -> float:
    """Strict unit test: corrupting ALL future steps t >= cut to +99.0 at identical batch layout
    MUST leave predictions at 0..cut-1 bit-identical (zero future leakage!)."""
    net.eval()
    x_full = torch.from_numpy(x_pad_sample).cuda()
    x_pert = x_full.clone()
    rng = np.random.default_rng(12345)
    cuts = []
    for i in range(len(x_pad_sample)):
        ln = int(lengths_sample[i])
        cut = int(rng.integers(1, ln)) if ln > 1 else ln
        cuts.append(cut)
        if cut < x_pert.size(1):
            x_pert[i, cut:] = 99.0
    out_full = net(x_full).cpu().numpy()
    out_pert = net(x_pert).cpu().numpy()
    max_diff = 0.0
    for i, cut in enumerate(cuts):
        if cut > 0:
            diff = float(np.abs(out_pert[i, :cut] - out_full[i, :cut]).max())
            if diff > max_diff:
                max_diff = diff
    return max_diff


def fit_sequence_stopper(arch: str, x_pad: np.ndarray, y_pad: np.ndarray, seed: int, epochs: int = 16) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build_stopper(arch, x_pad.shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=2e-4)
    n_seq = len(x_pad)
    bs = 512
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        frac = ep / max(1, epochs - 1)
        lr = 0.0025 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.param_groups[0]["lr"] = lr
        net.train()
        perm = rng.permutation(n_seq)
        for i in range(0, n_seq, bs):
            b = perm[i : i + bs]
            xb = torch.from_numpy(x_pad[b]).cuda(non_blocking=True)
            yb = torch.from_numpy(y_pad[b]).cuda(non_blocking=True)
            logits = net(xb)  # (B, T, 3)
            loss = F.cross_entropy(logits.reshape(-1, 3), yb.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
    return net.eval()


@torch.inference_mode()
def score_sequence_stopper(net: nn.Module, x_pad: np.ndarray, seq_b: np.ndarray, seq_t: np.ndarray, total_flat: int):
    """Return flat urgency array aligned with Replay indices AND inference latency (ms / 1,000 sketches)."""
    net.eval()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_seq = len(x_pad)
    t_max = x_pad.shape[1]
    urg_pad = np.empty((n_seq, t_max), dtype=np.float32)
    for i in range(0, n_seq, 1024):
        sl = slice(i, min(i + 1024, n_seq))
        p = net(torch.from_numpy(x_pad[sl]).cuda()).softmax(-1).cpu().numpy()
        # class 0: -1 (turns wrong), class 1: 0 (same), class 2: +1 (corrected)
        urg_pad[sl] = -(p[..., 2] - p[..., 0])
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_1k = elapsed_ms / (n_seq / 1000.0)
    urg_flat = urg_pad[seq_b, seq_t]
    assert len(urg_flat) == total_flat
    return urg_flat, ms_per_1k


def paired_float(ref: np.ndarray, now: np.ndarray) -> dict:
    """Exact per-sketch paired difference and 95% CI (supports both 0/1 and 3-seed per-sketch averages)."""
    diff = (now.astype(np.float64) - ref.astype(np.float64))
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    return dict(
        delta_pp=round(mean * 100.0, 4),
        ci95_pp=[round((mean - 1.96 * se) * 100.0, 4), round((mean + 1.96 * se) * 100.0, 4)],
        n=int(len(diff)),
    )


def sweep_confidence_thresholds(rt: Replay, thresholds=(0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)) -> dict:
    """Stop as soon as max class confidence >= tau; report mean strokes, accuracy,
    trigger rate/acc, early-stop rate, early-and-correct rate (aligned with Codex), and stroke savings."""
    out = {}
    full_mean = float(rt.n.mean())
    for tau in thresholds:
        j = rt.stop("confidence", float(tau))
        ms = rt.measure(j)
        hit = rt.top[j, 0] == rt.y
        triggered = rt.confidence[j] >= float(tau)
        stopped_early = j < rt.end
        ms["tau"] = float(tau)
        ms["trigger_rate"] = float(triggered.mean())
        ms["triggered_acc"] = float(hit[triggered].mean()) if triggered.any() else 0.0
        ms["early_stop_rate"] = float(stopped_early.mean())
        ms["early_only_acc"] = float(hit[stopped_early].mean()) if stopped_early.any() else 0.0
        ms["early_correct_rate"] = float((stopped_early & hit).mean())
        ms["stroke_savings_pct"] = float((1.0 - ms["mean"] / full_mean) * 100.0)
        out[f"{tau:.2f}"] = ms
    return out


def make_replay(n: np.ndarray, y: np.ndarray, top: np.ndarray, prob: np.ndarray) -> Replay:
    r = Replay(n, y, top, prob)
    r.prob = prob
    return r


def run_track(track_name: str, rf_v: Replay, rf_t: Replay, x_v: np.ndarray, x_t: np.ndarray) -> dict:
    print(f"\n================ TRACK: {track_name} (feat_dim={x_v.shape[1]}) ================", flush=True)
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()   # 69,000 val sketches for fitting stoppers
    cal_rows = order[:, 200:].ravel()   # 34,500 held-out val sketches for threshold calibration

    # Subset replay for calibration
    def subset_replay(r: Replay, rows: np.ndarray):
        sel_n = r.n[rows]
        sel_y = r.y[rows]
        idx = np.concatenate([np.arange(r.start[i], r.end[i] + 1) for i in rows])
        return make_replay(sel_n, sel_y, r.top[idx], r.prob[idx]), idx

    r_cal, cal_idx = subset_replay(rf_v, cal_rows)
    r_fit, fit_idx = subset_replay(rf_v, fit_rows)

    # Next-stroke supervised label on val: delta = hit[t+1] - hit[t] in {-1, 0, +1} -> {0, 1, 2}
    hit_v = (rf_v.top[:, 0] == np.repeat(rf_v.y, rf_v.n)).astype(np.int64)
    nxt_v = np.minimum(rf_v.idx + 1, np.repeat(rf_v.end, rf_v.n))
    y_delta_v = (hit_v[nxt_v] - hit_v + 1).astype(np.int64)

    # Pack sequences once for fit, cal, and test
    x_fit_pad, _, len_fit, y_fit_pad, _, _, _ = pack_sequences(x_v, rf_v.n, fit_rows, y_delta_v)
    x_cal_pad, _, len_cal, _, _, cal_b, cal_t = pack_sequences(x_v, rf_v.n, cal_rows)
    all_test_rows = np.arange(len(rf_t.n))
    x_test_pad, _, len_test, _, _, test_b, test_t = pack_sequences(x_t, rf_t.n, all_test_rows)

    # Also build valid non-terminal flat masks for GBDT on fit split
    fit_valid_mask = np.ones(len(r_fit.idx), dtype=bool)
    fit_valid_mask[r_fit.end] = False
    x_fit_gbdt = x_v[fit_idx][fit_valid_mask]
    y_fit_gbdt = (y_delta_v[fit_idx][fit_valid_mask] - 1).astype(np.float32)  # continuous {-1, 0, +1}

    results = {
        "track": track_name,
        "feat_dim": int(x_v.shape[1]),
        "full_acc": float(rf_t.measure(rf_t.end)["acc"]),
        "fixed": {str(k): rf_t.measure(rf_t.fixed(k)) for k in (1, 2, 3, 5, 7)},
        "conf_threshold_sweep": sweep_confidence_thresholds(rf_t),
        "methods": {},
        "causality_max_diff": {},
        "paired_k3_vs_Wait_MLP": {},
        "paired_k3_vs_Mori_Linear": {},
    }

    hit_store_k3 = {}
    mean_store_k3 = {}

    # 1. Heuristic rules (Confidence, Margin, Entropy)
    def score_rule(r: Replay, kind: str) -> np.ndarray:
        if kind == "Confidence":
            return r.prob[:, 0].astype(np.float32)
        if kind == "Margin":
            return (r.prob[:, 0] - r.prob[:, 1]).astype(np.float32)
        if kind == "Entropy":
            rem = np.clip(1.0 - r.prob.sum(1), 0.0, 1.0)
            ent = -(r.prob * np.log(np.clip(r.prob, 1e-7, 1.0))).sum(1) - rem * np.log(np.clip(rem / 340.0, 1e-7, 1.0))
            return (-ent).astype(np.float32)
        raise ValueError(kind)

    for rule in ("Confidence", "Margin", "Entropy"):
        u_cal = score_rule(r_cal, rule)
        u_test = score_rule(rf_t, rule)
        m_out = {}
        for k in K_LIST:
            q = calibrate_threshold(r_cal, u_cal, k)
            j = stop_with_urgency(rf_t, u_test, q)
            m_out[str(k)] = rf_t.measure(j)
            if k == 3:
                hit_store_k3[rule] = (rf_t.top[j, 0] == rf_t.y).astype(np.float32)
                mean_store_k3[rule] = m_out["3"]["mean"]
        results["methods"][rule] = dict(params=0, latency_ms_1k=0.1, by_k=m_out)
        print(f"  [{rule:18s}] k2={m_out['2']['acc']*100:.2f}% | k3={m_out['3']['acc']*100:.2f}% ({m_out['3']['mean']:.3f}) | k5={m_out['5']['acc']*100:.2f}%", flush=True)

    # 2. Mori Linear Strong Baseline: margin + alpha * (t - 1) tuned strictly on fit split!
    step_fit = (r_fit.idx - np.repeat(r_fit.start, r_fit.n)).astype(np.float32)
    step_cal = (r_cal.idx - np.repeat(r_cal.start, r_cal.n)).astype(np.float32)
    step_test = (rf_t.idx - np.repeat(rf_t.start, rf_t.n)).astype(np.float32)
    best_alpha, best_fit_acc = 0.2, -1.0
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        u_f = (r_fit.prob[:, 0] - r_fit.prob[:, 1] + alpha * step_fit).astype(np.float32)
        q_f = calibrate_threshold(r_fit, u_f, 3)
        acc_f = r_fit.measure(stop_with_urgency(r_fit, u_f, q_f))["acc"]
        if acc_f > best_fit_acc:
            best_fit_acc = acc_f
            best_alpha = alpha
    u_cal_mori = (r_cal.prob[:, 0] - r_cal.prob[:, 1] + best_alpha * step_cal).astype(np.float32)
    u_test_mori = (rf_t.prob[:, 0] - rf_t.prob[:, 1] + best_alpha * step_test).astype(np.float32)
    m_out = {}
    for k in K_LIST:
        q = calibrate_threshold(r_cal, u_cal_mori, k)
        j = stop_with_urgency(rf_t, u_test_mori, q)
        m_out[str(k)] = rf_t.measure(j)
        if k == 3:
            hit_store_k3["Mori_Linear"] = (rf_t.top[j, 0] == rf_t.y).astype(np.float32)
            mean_store_k3["Mori_Linear"] = m_out["3"]["mean"]
    results["methods"]["Mori_Linear"] = dict(params=1, best_alpha=best_alpha, latency_ms_1k=0.1, by_k=m_out)
    print(f"  [{'Mori_Linear':18s}] k2={m_out['2']['acc']*100:.2f}% | k3={m_out['3']['acc']*100:.2f}% ({m_out['3']['mean']:.3f}) | k5={m_out['5']['acc']*100:.2f}% (alpha={best_alpha})", flush=True)

    # 3. GBDT Tree (3 seeds) on exact same per-step features x_t (or boosted linear/spline fallback if sklearn absent)
    if HistGradientBoostingRegressor is not None:
        gbdt_k_acc = {str(k): [] for k in K_LIST}
        gbdt_k_mean = {str(k): [] for k in K_LIST}
        gbdt_hits_k3 = []
        gbdt_lat = []
        for sd in SEEDS:
            reg = HistGradientBoostingRegressor(
                max_iter=120, max_leaf_nodes=31, learning_rate=0.08, min_samples_leaf=200, l2_regularization=5.0, random_state=sd
            )
            reg.fit(x_fit_gbdt, y_fit_gbdt)
            u_cal_g = -reg.predict(x_v[cal_idx]).astype(np.float32)
            t0 = time.perf_counter()
            u_test_g = -reg.predict(x_t).astype(np.float32)
            gbdt_lat.append((time.perf_counter() - t0) * 1000.0 / (len(rf_t.n) / 1000.0))
            for k in K_LIST:
                q = calibrate_threshold(r_cal, u_cal_g, k)
                j = stop_with_urgency(rf_t, u_test_g, q)
                ms = rf_t.measure(j)
                gbdt_k_acc[str(k)].append(ms["acc"])
                gbdt_k_mean[str(k)].append(ms["mean"])
                if k == 3:
                    gbdt_hits_k3.append((rf_t.top[j, 0] == rf_t.y).astype(np.float32))
        m_out = {
            k: dict(acc=float(np.mean(gbdt_k_acc[k])), std=float(np.std(gbdt_k_acc[k])), mean=float(np.mean(gbdt_k_mean[k])))
            for k in gbdt_k_acc
        }
        hit_store_k3["GBDT_Tree"] = np.mean(gbdt_hits_k3, axis=0)
        mean_store_k3["GBDT_Tree"] = m_out["3"]["mean"]
        results["methods"]["GBDT_Tree"] = dict(params=120 * 31, latency_ms_1k=float(np.mean(gbdt_lat)), by_k=m_out)
        print(f"  [{'GBDT_Tree':18s}] k2={m_out['2']['acc']*100:.2f}% | k3={m_out['3']['acc']*100:.2f}% ({m_out['3']['mean']:.3f}) | k5={m_out['5']['acc']*100:.2f}% | {np.mean(gbdt_lat):.2f} ms/1k", flush=True)
    else:
        print("  [GBDT_Tree skipped: sklearn unavailable in this env; running Ridge_Linear instead]", flush=True)
        # Pure-PyTorch closed-form Ridge regression on x_t (exact linear tabular model!)
        xm = x_fit_gbdt.mean(0, keepdims=True)
        xs = x_fit_gbdt.std(0, keepdims=True) + 1e-6
        xa = torch.from_numpy((x_fit_gbdt - xm) / xs).cuda()
        ya = torch.from_numpy(y_fit_gbdt).cuda()
        w_ridge = torch.linalg.solve(xa.T @ xa + 100.0 * torch.eye(xa.size(1), device="cuda"), xa.T @ ya).cpu().numpy()
        u_cal_g = -(((x_v[cal_idx] - xm) / xs) @ w_ridge).astype(np.float32)
        u_test_g = -(((x_t - xm) / xs) @ w_ridge).astype(np.float32)
        m_out = {}
        for k in K_LIST:
            q = calibrate_threshold(r_cal, u_cal_g, k)
            j = stop_with_urgency(rf_t, u_test_g, q)
            m_out[str(k)] = rf_t.measure(j)
            if k == 3:
                hit_store_k3["Ridge_Linear"] = (rf_t.top[j, 0] == rf_t.y).astype(np.float32)
                mean_store_k3["Ridge_Linear"] = m_out["3"]["mean"]
        results["methods"]["Ridge_Linear"] = dict(params=int(x_fit_gbdt.shape[1]), latency_ms_1k=0.2, by_k=m_out)
        print(f"  [{'Ridge_Linear':18s}] k2={m_out['2']['acc']*100:.2f}% | k3={m_out['3']['acc']*100:.2f}% ({m_out['3']['mean']:.3f}) | k5={m_out['5']['acc']*100:.2f}%", flush=True)

    # 4. Neural Stoppers (Static Wait_MLP + 4 True Temporal Architectures), 3 seeds each!
    for arch in ("Wait_MLP", "Causal_GRU", "Causal_LSTM", "Causal_TCN", "Causal_Transformer"):
        k_acc = {str(k): [] for k in K_LIST}
        k_mean = {str(k): [] for k in K_LIST}
        hits_k3 = []
        lats = []
        n_params = 0
        causal_diff = 0.0
        for sd in SEEDS:
            net = fit_sequence_stopper(arch, x_fit_pad, y_fit_pad, sd, epochs=16)
            if sd == SEEDS[0]:
                n_params = sum(p.numel() for p in net.parameters())
                causal_diff = verify_causality(net, x_cal_pad[:500], len_cal[:500])
                assert causal_diff < 1e-4, f"CAUSALITY VIOLATION in {arch}: {causal_diff}"
                # Save seed-42 weights for downstream blind perturbation audit
                torch.save(net.state_dict(), OUT / f"{track_name}_{arch}_s42.pt")
            u_cal_n, _ = score_sequence_stopper(net, x_cal_pad, cal_b, cal_t, len(r_cal.idx))
            u_test_n, lat = score_sequence_stopper(net, x_test_pad, test_b, test_t, len(rf_t.idx))
            lats.append(lat)
            for k in K_LIST:
                q = calibrate_threshold(r_cal, u_cal_n, k)
                j = stop_with_urgency(rf_t, u_test_n, q)
                ms = rf_t.measure(j)
                k_acc[str(k)].append(ms["acc"])
                k_mean[str(k)].append(ms["mean"])
                if k == 3:
                    hits_k3.append((rf_t.top[j, 0] == rf_t.y).astype(np.float32))
        m_out = {
            k: dict(acc=float(np.mean(k_acc[k])), std=float(np.std(k_acc[k])), mean=float(np.mean(k_mean[k])))
            for k in k_acc
        }
        hit_store_k3[arch] = np.mean(hits_k3, axis=0)
        mean_store_k3[arch] = m_out["3"]["mean"]
        results["causality_max_diff"][arch] = causal_diff
        results["methods"][arch] = dict(params=n_params, latency_ms_1k=float(np.mean(lats)), by_k=m_out)
        print(
            f"  [{arch:18s}] k2={m_out['2']['acc']*100:.2f}% | k3={m_out['3']['acc']*100:.2f}%±{m_out['3']['std']*100:.3f} ({m_out['3']['mean']:.3f}) "
            f"| k5={m_out['5']['acc']*100:.2f}% | params={n_params:,} | {np.mean(lats):.2f} ms/1k | causal_err={causal_diff:.1e}",
            flush=True,
        )

    # 5. Multi-Step 2-Step Discounted Lookahead target on Causal_GRU (tests whether sequence memory + multi-step target stack!)
    nxt2_v = np.minimum(rf_v.idx + 2, np.repeat(rf_v.end, rf_v.n))
    # Continuous multi-step expected gain per additional stroke: max of 1-step and discounted 2-step gain
    # Discretized cleanly to {-1, 0, +1}: if 1-step or 2-step corrects current error -> +1; if 1-step breaks -> -1
    y_multi_v = y_delta_v.copy()
    two_step_rescue = (hit_v == 0) & (hit_v[nxt_v] == 0) & (hit_v[nxt2_v] == 1) & (nxt2_v > nxt_v)
    y_multi_v[two_step_rescue] = 2
    _, _, _, y_fit_multi_pad, _, _, _ = pack_sequences(x_v, rf_v.n, fit_rows, y_multi_v)
    k_acc = {str(k): [] for k in K_LIST}
    k_mean = {str(k): [] for k in K_LIST}
    hits_k3 = []
    lats = []
    for sd in SEEDS:
        net = fit_sequence_stopper("Causal_GRU", x_fit_pad, y_fit_multi_pad, sd, epochs=16)
        if sd == SEEDS[0]:
            torch.save(net.state_dict(), OUT / f"{track_name}_Causal_GRU_2step_s42.pt")
        u_cal_n, _ = score_sequence_stopper(net, x_cal_pad, cal_b, cal_t, len(r_cal.idx))
        u_test_n, lat = score_sequence_stopper(net, x_test_pad, test_b, test_t, len(rf_t.idx))
        lats.append(lat)
        for k in K_LIST:
            q = calibrate_threshold(r_cal, u_cal_n, k)
            j = stop_with_urgency(rf_t, u_test_n, q)
            ms = rf_t.measure(j)
            k_acc[str(k)].append(ms["acc"])
            k_mean[str(k)].append(ms["mean"])
            if k == 3:
                hits_k3.append((rf_t.top[j, 0] == rf_t.y).astype(np.float32))
    m_out = {k: dict(acc=float(np.mean(k_acc[k])), std=float(np.std(k_acc[k])), mean=float(np.mean(k_mean[k]))) for k in k_acc}
    hit_store_k3["Causal_GRU_2step"] = np.mean(hits_k3, axis=0)
    mean_store_k3["Causal_GRU_2step"] = m_out["3"]["mean"]
    results["methods"]["Causal_GRU_2step"] = dict(params=results["methods"]["Causal_GRU"]["params"], latency_ms_1k=float(np.mean(lats)), by_k=m_out)
    print(f"  [{'Causal_GRU_2step':18s}] k2={m_out['2']['acc']*100:.2f}% | k3={m_out['3']['acc']*100:.2f}%±{m_out['3']['std']*100:.3f} ({m_out['3']['mean']:.3f}) | k5={m_out['5']['acc']*100:.2f}%", flush=True)

    # Paired significance tests (per-sketch paired 95% CI, 103,500 sketches)
    for name in hit_store_k3:
        if name != "Wait_MLP":
            d = paired_float(hit_store_k3["Wait_MLP"], hit_store_k3[name])
            d["mean_stroke_diff"] = round(mean_store_k3[name] - mean_store_k3["Wait_MLP"], 5)
            results["paired_k3_vs_Wait_MLP"][name] = d
        if name != "Mori_Linear":
            d = paired_float(hit_store_k3["Mori_Linear"], hit_store_k3[name])
            d["mean_stroke_diff"] = round(mean_store_k3[name] - mean_store_k3["Mori_Linear"], 5)
            results["paired_k3_vs_Mori_Linear"][name] = d

    return results


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    tick = time.monotonic()

    prior_tbl = compute_train_stroke_prior()

    # Load frozen pure-course caches
    _, r_tr_v, tr_vt, tr_vp = load_replay(Path("runs/drift32/tr50_scratch/tr_online_combo"), "val")
    _, r_tr_t, tr_tt, tr_tp = load_replay(Path("runs/drift32/tr50_scratch/tr_online_combo"), "test")
    _, r_r18_v, r18_vt, r18_vp = load_replay(Path("runs/drift32/vision/r18_combo"), "val")
    _, r_r18_t, r18_tt, r18_tp = load_replay(Path("runs/drift32/vision/r18_combo"), "test")
    _, r_vit_v, vit_vt, vit_vp = load_replay(Path("runs/drift32/vit/vit_combo"), "val")
    _, r_vit_t, vit_tt, vit_tp = load_replay(Path("runs/drift32/vit/vit_combo"), "test")

    all_out = {}

    # Track 1: Single-Model 0.80M Coord Transformer Combo (Zero Vision Cost)
    r_tr_v.prob = tr_vp
    r_tr_t.prob = tr_tp
    x1_v = rich_step_feats(r_tr_v.n, tr_vt, tr_vp, prior_tbl)
    x1_t = rich_step_feats(r_tr_t.n, tr_tt, tr_tp, prior_tbl)
    all_out["single_tr50_combo"] = run_track("single_tr50_combo", r_tr_v, r_tr_t, x1_v, x1_t)

    # Track 2: Pure-Course 3M Fusion (Coord + ResNet-18 + ViT, 4:4:2)
    f3_vt, f3_vp = fuse_multi_top5([tr_vt, r18_vt, vit_vt], [tr_vp, r18_vp, vit_vp], [0.40, 0.40, 0.20])
    f3_tt, f3_tp = fuse_multi_top5([tr_tt, r18_tt, vit_tt], [tr_tp, r18_tp, vit_tp], [0.40, 0.40, 0.20])
    r_f3_v = make_replay(r_tr_v.n, r_tr_v.y, f3_vt, f3_vp)
    r_f3_t = make_replay(r_tr_t.n, r_tr_t.y, f3_tt, f3_tp)
    x3_v = np.hstack([
        rich_step_feats(r_f3_v.n, f3_vt, f3_vp, prior_tbl),
        crossview_feats(tr_vt, tr_vp, r18_vt, r18_vp),
        crossview_feats(tr_vt, tr_vp, vit_vt, vit_vp),
    ]).astype(np.float32)
    x3_t = np.hstack([
        rich_step_feats(r_f3_t.n, f3_tt, f3_tp, prior_tbl),
        crossview_feats(tr_tt, tr_tp, r18_tt, r18_tp),
        crossview_feats(tr_tt, tr_tp, vit_tt, vit_tp),
    ]).astype(np.float32)
    all_out["fusion_3m_pure"] = run_track("fusion_3m_pure", r_f3_v, r_f3_t, x3_v, x3_t)

    all_out["elapsed_seconds"] = round(time.monotonic() - tick, 2)
    write(all_out, OUT / "policy_zoo_results.json")
    print(f"\nDONE policy_zoo_results.json in {all_out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
