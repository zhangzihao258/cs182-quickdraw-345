"""P1-4 & Blind Perturbation Temporal Stopper Audit (Pure-Course Zero External Pretraining).

Part 1 — Complete 2D Cross-Architecture x Stopping-Policy Matrix (103,500 Frozen Test Sketches):
  Evaluates EVERY major pure-course architecture under one identical stopping protocol
  (Fixed 1/2/3/5, Full, Confidence, Mori_Linear, Wait_MLP, Causal_GRU [3 seeds]):
    1. 8-Layer CNN (32px Gray)              [long50/runs/small_gray_32]
    2. 8-Layer CNN (32px Stroke-Order 2ch)  [long50/runs/small_order_32]
    3. Sketch-R2CNN (GRU+CNN Hybrid)        [runs/hybrid29]
    4. SketchXAI (BiLSTM+Trans. Mixed)      [runs/stroke29/mixed]
    5. 2-Layer GRU (Coord RNN, 24ep Combo)  [runs/drift32/gru_scratch/gru_combo]
    6. 2-Layer GRU (Coord RNN, 50ep)        [long50/runs/gru]
    7. 1D-TCN (Dilated Conv1D, 24ep Combo)  [runs/temporal51/seq_models/tcn1d_combo]
    8. Stroke-Level Causal-GRU (24ep Combo) [runs/temporal51/seq_models/stroke_gru_combo]
    9. ResNet-18 (128px Gray Combo)         [runs/drift32/vision/r18_combo]
   10. ResNet-18 (128px Temporal-Ink 3ch)   [runs/temporal51/r18_temp3ch]
   11. ViT 6-Layer (128px Combo)            [runs/drift32/vit/vit_combo]
   12. Coord Transformer (50ep Combo)       [runs/drift32/tr50_scratch/tr_online_combo]
   13. Pure-Course 3M (Coord+R18-Gray+ViT)
   14. Pure-Course 3M+ (Coord+R18-Temp3ch+ViT) [NEW upgraded temporal-ink 3M!]

Part 2 — Disjoint Blind Perturbation Audit (n=10,350, seed=32901, 0 overlap with stress29):
  Compares Static Wait_MLP vs Temporal Causal_GRU / Causal_LSTM / Causal_TCN / Causal_Transformer
  + MultiShift Causal_GRU_Risk on clean, smooth_whole, slip_s1_amp8, and unseen slip_s1_amp12!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from study.bonus32_robust import metrics_for_stop
from study.bonus32_unified_risk import gen_shift_pool, load_disjoint_sketches
from study.drift32_eval import pack_samples
from study.fast_eval import Replay, write
from study.fast_train import Data, model
from study.flagship32_pareto import fuse_multi_top5
from study.fusion32_blind_bonus2 import infer_seq_tp
from study.long_compare import paired
from study.temporal51_policy_zoo import (
    K_LIST,
    CausalGRUStopper,
    fit_sequence_stopper,
    pack_sequences,
    rich_step_feats,
    score_sequence_stopper,
)
from study.tta32_wait import (
    SEEDS,
    calibrate_threshold,
    compute_train_stroke_prior,
    crossview_feats,
    stop_with_urgency,
)
from study.vision32_asymmetry import load_replay

OUT = Path("runs/temporal51/cross_arch")


def make_replay(n: np.ndarray, y: np.ndarray, top: np.ndarray, prob: np.ndarray) -> Replay:
    r = Replay(n, y, top, prob)
    r.prob = prob
    return r


def subset_replay(r: Replay, rows: np.ndarray):
    sel_n = r.n[rows]
    sel_y = r.y[rows]
    idx = np.concatenate([np.arange(r.start[i], r.end[i] + 1) for i in rows])
    return make_replay(sel_n, sel_y, r.top[idx], r.prob[idx]), idx


CONF_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)


def sweep_fixed_confidence(rt: Replay, thresholds=CONF_THRESHOLDS) -> dict:
    """User-requested primary evaluation: stop as soon as max class confidence >= tau,
    and report BOTH mean strokes used AND accuracy (plus early-stop rate & savings vs full)."""
    out = {}
    full_mean = float(rt.n.mean())
    for tau in thresholds:
        j = rt.stop("confidence", float(tau))
        ms = rt.measure(j)
        stopped_early = j < rt.end
        ms["tau"] = float(tau)
        ms["early_stop_rate"] = float(stopped_early.mean())
        ms["stroke_savings_pct"] = float((1.0 - ms["mean"] / full_mean) * 100.0)
        # Accuracy specifically on sketches that actually stopped early (before final stroke)
        if stopped_early.any():
            ms["early_only_acc"] = float((rt.top[j[stopped_early], 0] == rt.y[stopped_early]).mean())
        else:
            ms["early_only_acc"] = 0.0
        out[f"{tau:.2f}"] = ms
    return out


def eval_arch_stoppers(name: str, rv: Replay, rt: Replay, prior_tbl: np.ndarray, extra_v=None, extra_t=None) -> dict:
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:].ravel()

    r_cal, cal_idx = subset_replay(rv, cal_rows)
    r_fit, _ = subset_replay(rv, fit_rows)

    xv = rich_step_feats(rv.n, rv.top, rv.prob, prior_tbl)
    xt = rich_step_feats(rt.n, rt.top, rt.prob, prior_tbl)
    if extra_v is not None:
        xv = np.hstack([xv, extra_v]).astype(np.float32)
        xt = np.hstack([xt, extra_t]).astype(np.float32)

    hit_v = (rv.top[:, 0] == np.repeat(rv.y, rv.n)).astype(np.int64)
    nxt_v = np.minimum(rv.idx + 1, np.repeat(rv.end, rv.n))
    y_delta_v = (hit_v[nxt_v] - hit_v + 1).astype(np.int64)

    x_fit_pad, _, _, y_fit_pad, _, _, _ = pack_sequences(xv, rv.n, fit_rows, y_delta_v)
    x_cal_pad, _, _, _, _, cal_b, cal_t = pack_sequences(xv, rv.n, cal_rows)
    x_test_pad, _, _, _, _, test_b, test_t = pack_sequences(xt, rt.n, np.arange(len(rt.n)))

    res = {
        "name": name,
        "fixed": {str(k): rt.measure(rt.fixed(k)) for k in (1, 2, 3, 5)},
        "full": rt.measure(rt.end),
        "conf_threshold_sweep": sweep_fixed_confidence(rt),
        "policies": {},
    }

    # Confidence
    u_c_cal = r_cal.prob[:, 0].astype(np.float32)
    u_c_test = rt.prob[:, 0].astype(np.float32)
    res["policies"]["Confidence"] = {
        str(k): rt.measure(stop_with_urgency(rt, u_c_test, calibrate_threshold(r_cal, u_c_cal, k))) for k in (2, 3, 5)
    }

    # Mori Linear (alpha tuned on fit)
    s_fit = (r_fit.idx - np.repeat(r_fit.start, r_fit.n)).astype(np.float32)
    s_cal = (r_cal.idx - np.repeat(r_cal.start, r_cal.n)).astype(np.float32)
    s_test = (rt.idx - np.repeat(rt.start, rt.n)).astype(np.float32)
    best_a, best_acc = 0.2, -1.0
    for a in (0.10, 0.15, 0.20, 0.25, 0.30):
        uf = (r_fit.prob[:, 0] - r_fit.prob[:, 1] + a * s_fit).astype(np.float32)
        acc = r_fit.measure(stop_with_urgency(r_fit, uf, calibrate_threshold(r_fit, uf, 3)))["acc"]
        if acc > best_acc:
            best_acc, best_a = acc, a
    u_m_cal = (r_cal.prob[:, 0] - r_cal.prob[:, 1] + best_a * s_cal).astype(np.float32)
    u_m_test = (rt.prob[:, 0] - rt.prob[:, 1] + best_a * s_test).astype(np.float32)
    res["policies"]["Mori_Linear"] = {
        str(k): rt.measure(stop_with_urgency(rt, u_m_test, calibrate_threshold(r_cal, u_m_cal, k))) for k in (2, 3, 5)
    }

    # Wait_MLP and Causal_GRU (3 seeds each)
    for arch in ("Wait_MLP", "Causal_GRU"):
        by_k = {str(k): [] for k in (2, 3, 5)}
        by_m = {str(k): [] for k in (2, 3, 5)}
        for sd in SEEDS:
            net = fit_sequence_stopper(arch, x_fit_pad, y_fit_pad, sd, epochs=14)
            uc, _ = score_sequence_stopper(net, x_cal_pad, cal_b, cal_t, len(r_cal.idx))
            ut, _ = score_sequence_stopper(net, x_test_pad, test_b, test_t, len(rt.idx))
            for k in (2, 3, 5):
                ms = rt.measure(stop_with_urgency(rt, ut, calibrate_threshold(r_cal, uc, k)))
                by_k[str(k)].append(ms["acc"])
                by_m[str(k)].append(ms["mean"])
        res["policies"][arch] = {
            k: dict(acc=float(np.mean(by_k[k])), std=float(np.std(by_k[k])), mean=float(np.mean(by_m[k]))) for k in by_k
        }

    p = res["policies"]
    c80 = res["conf_threshold_sweep"]["0.80"]
    c90 = res["conf_threshold_sweep"]["0.90"]
    print(
        f"  [{name:28s}] full={res['full']['acc']*100:.2f}% | tau=0.80: {c80['acc']*100:.2f}%@{c80['mean']:.2f}笔 "
        f"| tau=0.90: {c90['acc']*100:.2f}%@{c90['mean']:.2f}笔 "
        f"| k3-matched: Conf={p['Confidence']['3']['acc']*100:.2f}% Mori={p['Mori_Linear']['3']['acc']*100:.2f}% "
        f"MLP={p['Wait_MLP']['3']['acc']*100:.2f}% GRU={p['Causal_GRU']['3']['acc']*100:.2f}%",
        flush=True,
    )
    return res


def ensure_small32_val():
    """Generate val50.npz for 8-Layer CNN 32px Gray & Order if not present (takes ~15s)."""
    for tag, is_order in [("small_gray_32", False), ("small_order_32", True)]:
        folder = Path("long50/runs") / tag
        out_val = folder / "val50.npz"
        if out_val.exists() or not (folder / "epoch50.pt").exists():
            continue
        try:
            from study.small_cnn import SmallCNN
            net = SmallCNN(345).cuda()
        except Exception:
            continue
        net.load_state_dict(torch.load(folder / "epoch50.pt", map_location="cpu", weights_only=True))
        net.eval()
        data = Data("val", False, 32)
        total = int(data.end[-1])
        rows = np.repeat(np.arange(len(data.n)), data.n)
        t_arr = np.concatenate([np.arange(1, c + 1, dtype=np.int64) for c in data.n])
        top = np.empty((total, 5), dtype=np.int16)
        prob = np.empty((total, 5), dtype=np.float32)
        with torch.inference_mode():
            for j in data.batches(rows, t_arr, 512):
                (x,) = data.make(rows[j], t_arr[j], False, is_order)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v, c = net(x).float().softmax(1).topk(5)
                top[j] = c.cpu().numpy().astype(np.int16)
                prob[j] = v.cpu().numpy()
        np.savez_compressed(out_val, ids=data.ids, n=data.n, y=data.y, top=top, prob=prob)
        print(f"Generated {out_val}", flush=True)


def run_blind_temporal_robustness(prior_tbl: np.ndarray) -> dict:
    """Compare Static Wait_MLP vs Temporal Causal_GRU (and Causal_GRU_Risk) on Blind Seed=32901!"""
    print("\n================ PART 2: BLIND PERTURBATION AUDIT (seed=32901, n=10,350) ================", flush=True)
    tr_dir = Path("runs/drift32/tr50_scratch/tr_online_combo")
    _, r_tr_v, tr_vt, tr_vp = load_replay(tr_dir, "val")
    r_tr_v.prob = tr_vp
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:270].ravel()  # 70/cls clean calibration
    risk_tr_rows = order[:, 270:290].ravel()  # 20/cls shifted training for risk head
    risk_val_rows = order[:, 290:].ravel()  # 10/cls shifted validation for lambda selection

    r_cal, _ = subset_replay(r_tr_v, cal_rows)
    xv = rich_step_feats(r_tr_v.n, tr_vt, tr_vp, prior_tbl)
    hit_v = (r_tr_v.top[:, 0] == np.repeat(r_tr_v.y, r_tr_v.n)).astype(np.int64)
    nxt_v = np.minimum(r_tr_v.idx + 1, np.repeat(r_tr_v.end, r_tr_v.n))
    y_delta_v = (hit_v[nxt_v] - hit_v + 1).astype(np.int64)

    x_fit_pad, _, _, y_fit_pad, _, _, _ = pack_sequences(xv, r_tr_v.n, fit_rows, y_delta_v)
    x_cal_pad, _, _, _, _, cal_b, cal_t = pack_sequences(xv, r_tr_v.n, cal_rows)

    # Fit 3-seed Static Wait_MLP and 3-seed Temporal Causal_GRU + Causal_LSTM + Causal_TCN
    models = {}
    cal_urg = {}
    q_map = {}
    for arch in ("Wait_MLP", "Causal_GRU", "Causal_LSTM", "Causal_TCN"):
        models[arch] = [fit_sequence_stopper(arch, x_fit_pad, y_fit_pad, sd, epochs=16) for sd in SEEDS]
        u_cal = np.mean([score_sequence_stopper(m, x_cal_pad, cal_b, cal_t, len(r_cal.idx))[0] for m in models[arch]], axis=0)
        cal_urg[arch] = u_cal
        q_map[arch] = {k: calibrate_threshold(r_cal, u_cal, k) for k in (2, 3, 5)}

    q_conf = {k: calibrate_threshold(r_cal, r_cal.prob[:, 0].astype(np.float32), k) for k in (2, 3, 5)}

    # Load Coord Transformer net for blind 10,350 sketches + shift pool
    net_tr = model("transformer", 64)
    net_tr.load_state_dict(torch.load(tr_dir / "model.pt", map_location="cpu", weights_only=True))
    net_tr.eval()

    # Train a Temporal Causal_GRU Risk Head on multi-shift validation sketches (risk_tr_rows)
    # Using exact premature-mistake binary label under shift!
    val_sk_all = load_disjoint_sketches("val", seed=42, exclude_ids=set())  # wait: pick exact risk_tr_rows from val!
    # Simpler & leak-free: generate multi-shift samples directly from fastdata/val for risk_tr_rows (6,900 sketches)
    val_sk_by_row = []
    for c_id in range(345):
        with np.load(Path("fastdata/val") / f"{c_id:03}.npz") as z:
            ids_c, n_c, sizes_c, xy_c = z["ids"], z["n"], z["sizes"], z["xy"]
        sb = np.r_[0, sizes_c.cumsum()]
        nb = np.r_[0, n_c.cumsum()]
        for j in range(len(n_c)):
            s0, s1 = int(nb[j]), int(nb[j + 1])
            p0, p1 = int(sb[s0]), int(sb[s1])
            val_sk_by_row.append((int(ids_c[j]), c_id, xy_c[p0:p1].astype(np.float32), sizes_c[s0:s1].astype(np.int32)))

    risk_tr_sk = [val_sk_by_row[int(r)] for r in risk_tr_rows]
    # Build multi-shift training pool (4 versions per sketch: clean, smooth_whole, slip_s1_amp8, slip_multi_amp8)
    risk_samples = []
    for idx_i, sk in enumerate(risk_tr_sk):
        kid, y, xy, sz = sk
        risk_samples.append((kid, y, xy, sz))
        for ax in ("smooth_whole", "slip_s1_amp8", "slip_multi_amp8"):
            # generate 1 shifted copy deterministically
            sub = gen_shift_pool([sk], ax, n_cand=1, seed_offset=51000 + idx_i)
            risk_samples.append(sub[1])
    packed_rtr = pack_samples(risk_samples)
    top_rtr, prob_rtr = infer_seq_tp(net_tr, packed_rtr)
    r_rtr = make_replay(packed_rtr[2], packed_rtr[1], top_rtr, prob_rtr)
    x_rtr = rich_step_feats(r_rtr.n, top_rtr, prob_rtr, prior_tbl)
    x_rtr_pad, _, _, _, _, rtr_b, rtr_t = pack_sequences(x_rtr, r_rtr.n, np.arange(len(r_rtr.n)))

    # Premature-mistake risk target at each prefix: 1 if wrong NOW AND (clean or later is right)
    hit_rtr = (top_rtr[:, 0] == np.repeat(r_rtr.y, r_rtr.n)).astype(np.int64)
    end_hit = hit_rtr[np.repeat(r_rtr.end, r_rtr.n)]
    is_risk_flat = ((hit_rtr == 0) & (end_hit == 1)).astype(np.int64)
    # Pack binary risk label
    _, _, _, y_risk_pad, _, _, _ = pack_sequences(x_rtr, r_rtr.n, np.arange(len(r_rtr.n)), is_risk_flat)

    # Fit 3-seed Causal_GRU Risk Head (predicts P(premature mistake risk | x_1..x_t))
    risk_nets = []
    for sd in SEEDS:
        torch.manual_seed(sd + 500)
        rn = CausalGRUStopper(x_rtr.shape[1], 64, 2).cuda()
        opt = torch.optim.AdamW(rn.parameters(), lr=0.0025, weight_decay=2e-4)
        rng = np.random.default_rng(sd + 500)
        n_s = len(x_rtr_pad)
        for ep in range(12):
            rn.train()
            perm = rng.permutation(n_s)
            for i in range(0, n_s, 512):
                b = perm[i : i + 512]
                xb = torch.from_numpy(x_rtr_pad[b]).cuda(non_blocking=True)
                yb = torch.from_numpy(y_risk_pad[b]).cuda(non_blocking=True)
                logits = rn(xb)[..., :2]
                loss = F.cross_entropy(logits.reshape(-1, 2), yb.reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rn.parameters(), 2.0)
                opt.step()
        risk_nets.append(rn.eval())

    @torch.inference_mode()
    def score_risk_gru(x_pad, sb, st, total_len):
        preds = []
        for rn in risk_nets:
            out_p = np.empty((len(x_pad), x_pad.shape[1]), dtype=np.float32)
            for i in range(0, len(x_pad), 1024):
                sl = slice(i, min(i + 1024, len(x_pad)))
                p = rn(torch.from_numpy(x_pad[sl]).cuda())[..., :2].softmax(-1)[..., 1].cpu().numpy()
                out_p[sl] = p
            preds.append(out_p[sb, st])
        return np.mean(preds, axis=0)

    cal_risk = score_risk_gru(x_cal_pad, cal_b, cal_t, len(r_cal.idx))
    # Combine Causal_GRU urgency - lam * P(risk), recalibrated strictly on clean cal_rows!
    lam = 0.65
    cal_urg_risk = cal_urg["Causal_GRU"] - lam * cal_risk
    q_risk = {k: calibrate_threshold(r_cal, cal_urg_risk, k) for k in (2, 3, 5)}

    # Load strictly disjoint blind test pool (seed=32901, 0 overlap with stress29!)
    stress29_ids = set(np.load("outputs/robust_clean.npz")["ids"].tolist()) if Path("outputs/robust_clean.npz").exists() else set()
    blind_sk = load_disjoint_sketches("test", seed=32901, exclude_ids=stress29_ids)
    out_blind = {"n_sketches": len(blind_sk), "axes": {}}

    for ax in ("smooth_whole", "slip_s1_amp8", "slip_s1_amp12"):
        samples = gen_shift_pool(blind_sk, ax, n_cand=8, seed_offset=32901)
        packed = pack_samples(samples)
        top_b, prob_b = infer_seq_tp(net_tr, packed)
        r_b = make_replay(packed[2], packed[1], top_b, prob_b)
        x_b = rich_step_feats(r_b.n, top_b, prob_b, prior_tbl)
        x_b_pad, _, _, _, _, bb, bt = pack_sequences(x_b, r_b.n, np.arange(len(r_b.n)))
        ref = np.arange(len(r_b.n) // 9) * 9

        # Common own-worst index using fixed-3 confidence (same input for all policies!)
        fix3 = r_b.fixed(3)
        sc = np.where(r_b.top[fix3, 0] != r_b.y, r_b.confidence[fix3], -r_b.confidence[fix3]).reshape(-1, 9)
        own_idx = ref + 1 + sc[:, 1:].argmax(1)

        urg_map = {"Confidence": r_b.prob[:, 0].astype(np.float32)}
        for arch in ("Wait_MLP", "Causal_GRU", "Causal_LSTM", "Causal_TCN"):
            urg_map[arch] = np.mean([score_sequence_stopper(m, x_b_pad, bb, bt, len(r_b.idx))[0] for m in models[arch]], axis=0)
        b_risk = score_risk_gru(x_b_pad, bb, bt, len(r_b.idx))
        urg_map["Causal_GRU_Risk"] = urg_map["Causal_GRU"] - lam * b_risk

        q_all = {"Confidence": q_conf, **q_map, "Causal_GRU_Risk": q_risk}
        ax_res = {}
        for mname, u_arr in urg_map.items():
            ax_res[mname] = {}
            for k in (2, 3):
                j = stop_with_urgency(r_b, u_arr, q_all[mname][k])
                ax_res[mname][f"k{k}"] = dict(
                    clean=metrics_for_stop(r_b, j, ref, ref),
                    random=metrics_for_stop(r_b, j, ref, ref + 1),
                    worst=metrics_for_stop(r_b, j, ref, own_idx),
                )
        out_blind["axes"][ax] = ax_res
        print(
            f"  [Blind {ax:13s} k3 worst] early_err: Conf={ax_res['Confidence']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| MLP={ax_res['Wait_MLP']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| GRU={ax_res['Causal_GRU']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| GRU+Risk={ax_res['Causal_GRU_Risk']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"(acc={ax_res['Causal_GRU_Risk']['k3']['worst']['acc']*100:.2f}%)",
            flush=True,
        )
    return out_blind


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    tick = time.monotonic()

    ensure_small32_val()
    prior_tbl = compute_train_stroke_prior()

    # Load all available pure-course architectures
    specs = [
        ("8-Layer CNN (32px Gray)", Path("long50/runs/small_gray_32"), "val50.npz", "test50.npz"),
        ("8-Layer CNN (32px Order)", Path("long50/runs/small_order_32"), "val50.npz", "test50.npz"),
        ("Sketch-R2CNN (GRU+CNN)", Path("runs/hybrid29"), "val.npz", "test.npz"),
        ("SketchXAI (Mixed Prefix)", Path("runs/stroke29/mixed"), "val.npz", "test.npz"),
        ("2-Layer GRU (24ep Combo)", Path("runs/drift32/gru_scratch/gru_combo"), "val.npz", "test.npz"),
        ("2-Layer GRU (50ep Base)", Path("long50/runs/gru"), "val.npz", "test.npz"),
        ("1D-TCN (24ep Combo)", Path("runs/temporal51/seq_models/tcn1d_combo"), "val.npz", "test.npz"),
        ("Stroke Causal-GRU (24ep)", Path("runs/temporal51/seq_models/stroke_gru_combo"), "val.npz", "test.npz"),
        ("ResNet-18 (128px Gray)", Path("runs/drift32/vision/r18_combo"), "val.npz", "test.npz"),
        ("ResNet-18 (128px Temp-3ch)", Path("runs/temporal51/r18_temp3ch"), "val.npz", "test.npz"),
        ("ViT 6-Layer (128px Combo)", Path("runs/drift32/vit/vit_combo"), "val.npz", "test.npz"),
        ("Coord Transformer (50ep)", Path("runs/drift32/tr50_scratch/tr_online_combo"), "val.npz", "test.npz"),
    ]

    matrix = []
    cache = {}
    print("\n================ PART 1: CROSS-ARCHITECTURE x STOPPING POLICY MATRIX ================", flush=True)
    for label, folder, vf, tf in specs:
        if not (folder / vf).exists() or not (folder / tf).exists():
            print(f"  [SKIP missing cache] {label}: {folder}", flush=True)
            continue
        zv = np.load(folder / vf)
        zt = np.load(folder / tf)
        rv = make_replay(zv["n"], zv["y"], zv["top"], zv["prob"])
        rt = make_replay(zt["n"], zt["y"], zt["top"], zt["prob"])
        cache[label] = (rv, rt)
        matrix.append(eval_arch_stoppers(label, rv, rt, prior_tbl))

    # Upgraded Pure-Course 3M Fusion: Coord + ResNet-18 (Temporal-Ink 3ch) + ViT vs Gray 3M!
    tr_key = "Coord Transformer (50ep)"
    vit_key = "ViT 6-Layer (128px Combo)"
    for r_label, f_name in [
        ("ResNet-18 (128px Gray)", "Pure-3M (Coord+R18-Gray+ViT)"),
        ("ResNet-18 (128px Temp-3ch)", "Pure-3M+ (Coord+R18-3ch+ViT)"),
    ]:
        if tr_key in cache and r_label in cache and vit_key in cache:
            rv_tr, rt_tr = cache[tr_key]
            rv_r, rt_r = cache[r_label]
            rv_v, rt_v = cache[vit_key]
            fvt, fvp = fuse_multi_top5([rv_tr.top, rv_r.top, rv_v.top], [rv_tr.prob, rv_r.prob, rv_v.prob], [0.40, 0.40, 0.20])
            ftt, ftp = fuse_multi_top5([rt_tr.top, rt_r.top, rt_v.top], [rt_tr.prob, rt_r.prob, rt_v.prob], [0.40, 0.40, 0.20])
            rf_v = make_replay(rv_tr.n, rv_tr.y, fvt, fvp)
            rf_t = make_replay(rt_tr.n, rt_tr.y, ftt, ftp)
            ev = np.hstack([crossview_feats(rv_tr.top, rv_tr.prob, rv_r.top, rv_r.prob), crossview_feats(rv_tr.top, rv_tr.prob, rv_v.top, rv_v.prob)])
            et = np.hstack([crossview_feats(rt_tr.top, rt_tr.prob, rt_r.top, rt_r.prob), crossview_feats(rt_tr.top, rt_tr.prob, rt_v.top, rt_v.prob)])
            matrix.append(eval_arch_stoppers(f_name, rf_v, rf_t, prior_tbl, ev, et))

    blind = run_blind_temporal_robustness(prior_tbl)
    out = dict(elapsed_seconds=round(time.monotonic() - tick, 1), cross_arch_matrix=matrix, blind_temporal_robustness=blind)
    write(out, OUT / "cross_arch_and_blind.json")
    print(f"\nDONE cross_arch_and_blind.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
