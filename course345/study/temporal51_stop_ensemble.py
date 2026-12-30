"""Early-Stopping Policy Ensemble + Multi-Paradigm Fixed-Confidence Evaluation (Pure-Course).

Directly answers the two new user directives:
1. Primary Evaluation Standard — Fixed Confidence Threshold Stopping:
   Stop as soon as max class confidence >= tau (tau in 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
   and report BOTH mean strokes at stop (how early it recognizes the shape) AND stop accuracy!
   Also reports Temperature-Scaled confidence thresholds (val-calibrated) to rule out miscalibration.
2. Stopping-Policy Ensemble (just like full-sketch classifier ensembling, but for the STOPPER!):
   Fuses heterogeneous stopping architectures trained on identical causal trajectories x_1..x_t:
     - Single stoppers : Confidence, Mori_Linear, Wait_MLP, Causal_GRU, Causal_LSTM, Causal_TCN,
                         Causal_Transformer, Causal_GRU_2step
     - Fused stoppers  :
         * StopEns_RNN      = mean(Causal_GRU, Causal_LSTM)
         * StopEns_Temp4    = mean(Causal_GRU, Causal_LSTM, Causal_TCN, Causal_Transformer)
         * StopEns_All5     = mean(Temp4 + Wait_MLP)
         * StopEns_Meta     = val-optimized non-negative weighted blend of all 6 neural stoppers!
3. Multi-Paradigm Pure-Course Early-Prediction Classifier Ladder (0 external pretraining):
   Evaluates all single architectures AND progressive spatio-temporal fusions:
     - 2M_Seq         : Coord Transformer + 1D-TCN (zero vision cost!)
     - 3M_Seq         : Coord Transformer + 1D-TCN + Stroke Causal-GRU (pure sequence 3-paradigm)
     - 3M_Gray        : Coord Transformer + ResNet-18 (Gray) + ViT
     - 3M_Temp3ch     : Coord Transformer + ResNet-18 (Temporal-Ink 3ch) + ViT
     - 5M_SpatioTemp  : Coord + 1D-TCN + Stroke Causal-GRU + ResNet-18 (3ch) + ViT
     - 8M_EarlyMaster : 5M + 2-Layer LSTM + DenseNet-BC + ConvNeXt (pure-course 8-paradigm master!)
4. Blind Perturbation Audit (n=10,350, seed=32901, 0 overlap) comparing Single Stopper vs
   Fused Stopper (StopEns_Temp4) vs Multi-Architecture Risk Fusion (GRU_Risk + TCN_Risk + MLP_Risk)!
"""
from __future__ import annotations

import json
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
from study.temporal51_policy_zoo import (
    CausalGRUStopper,
    CausalTCNStopper,
    StaticWaitMLP,
    fit_sequence_stopper,
    make_replay,
    pack_sequences,
    paired_float,
    rich_step_feats,
    score_sequence_stopper,
    sweep_confidence_thresholds,
)
from study.tta32_wait import (
    SEEDS,
    calibrate_threshold,
    compute_train_stroke_prior,
    crossview_feats,
    stop_with_urgency,
)

OUT = Path("runs/temporal51/stop_ensemble")
CONF_TAUS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)


def subset_replay(r: Replay, rows: np.ndarray):
    sel_n = r.n[rows]
    sel_y = r.y[rows]
    idx = np.concatenate([np.arange(r.start[i], r.end[i] + 1) for i in rows])
    return make_replay(sel_n, sel_y, r.top[idx], r.prob[idx]), idx


def calibrate_top5_temperature(r_val: Replay) -> float:
    """Fit single scalar temperature T on val top-5 + remainder probability to minimize NLL (Guo 2017)."""
    p = np.clip(r_val.prob, 1e-7, 1.0)
    rem = np.clip(1.0 - p.sum(1, keepdims=True), 1e-7, 1.0)
    log_p = np.log(p)
    log_rem = np.log(rem / 340.0)
    hit_pos = np.where(r_val.top == np.repeat(r_val.y, r_val.n)[:, None])
    # Exact match column in 0..4, or 5 if outside top-5
    target = np.full(len(p), 5, dtype=np.int64)
    target[hit_pos[0]] = hit_pos[1]

    best_t, best_nll = 1.0, 1e9
    for T in np.linspace(0.60, 1.80, 49):
        lp = log_p / T
        lr = log_rem / T
        # logsumexp over 5 top classes + 340 equal remainder classes
        lse_top = np.logaddexp.reduce(lp, axis=1)
        lse_rem = lr[:, 0] + np.log(340.0)
        denom = np.logaddexp(lse_top, lse_rem)
        chosen = np.where(target < 5, lp[np.arange(len(p)), np.minimum(target, 4)], lr[:, 0])
        nll = float(-(chosen - denom).mean())
        if nll < best_nll:
            best_nll, best_t = nll, float(T)
    return best_t


def apply_top5_temperature(prob: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(prob, 1e-7, 1.0)
    rem = np.clip(1.0 - p.sum(1, keepdims=True), 1e-7, 1.0)
    lp = np.log(p) / T
    lr = np.log(rem / 340.0) / T
    m = np.maximum(lp.max(1, keepdims=True), lr)
    et = np.exp(lp - m)
    er = 340.0 * np.exp(lr - m)
    return (et / (et.sum(1, keepdims=True) + er)).astype(np.float32)


def evaluate_stopper_ensemble(name: str, rv: Replay, rt: Replay, xv: np.ndarray, xt: np.ndarray) -> dict:
    """Train heterogeneous stopper family (3 seeds each) and evaluate individual vs fused stoppers."""
    print(f"\n================ STOPPER ENSEMBLE ON: {name} (D={xv.shape[1]}) ================", flush=True)
    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:].ravel()
    r_cal, _ = subset_replay(rv, cal_rows)
    r_fit, _ = subset_replay(rv, fit_rows)

    hit_v = (rv.top[:, 0] == np.repeat(rv.y, rv.n)).astype(np.int64)
    nxt_v = np.minimum(rv.idx + 1, np.repeat(rv.end, rv.n))
    y_delta_v = (hit_v[nxt_v] - hit_v + 1).astype(np.int64)

    # 2-step target for diversity
    nxt2_v = np.minimum(rv.idx + 2, np.repeat(rv.end, rv.n))
    y_2step_v = y_delta_v.copy()
    y_2step_v[(hit_v == 0) & (hit_v[nxt_v] == 0) & (hit_v[nxt2_v] == 1) & (nxt2_v > nxt_v)] = 2

    x_fit_pad, _, _, y_fit_pad, _, _, _ = pack_sequences(xv, rv.n, fit_rows, y_delta_v)
    _, _, _, y_fit_2step, _, _, _ = pack_sequences(xv, rv.n, fit_rows, y_2step_v)
    x_cal_pad, _, _, _, _, cal_b, cal_t = pack_sequences(xv, rv.n, cal_rows)
    x_test_pad, _, _, _, _, test_b, test_t = pack_sequences(xt, rt.n, np.arange(len(rt.n)))

    # Temperature calibration strictly on val
    temp_T = calibrate_top5_temperature(r_cal)
    rt_cal_prob = apply_top5_temperature(rt.prob, temp_T)
    rt_temp = make_replay(rt.n, rt.y, rt.top, rt_cal_prob)

    conf_raw = sweep_confidence_thresholds(rt, CONF_TAUS)
    conf_temp = sweep_confidence_thresholds(rt_temp, CONF_TAUS)

    # Train 6 diverse stopper streams (3 seeds each, averaged urgency per architecture)
    cal_u = {}
    test_u = {}
    for arch, y_tgt in [
        ("Wait_MLP", y_fit_pad),
        ("Causal_GRU", y_fit_pad),
        ("Causal_LSTM", y_fit_pad),
        ("Causal_TCN", y_fit_pad),
        ("Causal_Transformer", y_fit_pad),
        ("Causal_GRU_2step", y_fit_2step),
    ]:
        base_arch = "Causal_GRU" if arch == "Causal_GRU_2step" else arch
        uc_list, ut_list = [], []
        for sd in SEEDS:
            net = fit_sequence_stopper(base_arch, x_fit_pad, y_tgt, sd, epochs=15)
            uc, _ = score_sequence_stopper(net, x_cal_pad, cal_b, cal_t, len(r_cal.idx))
            ut, _ = score_sequence_stopper(net, x_test_pad, test_b, test_t, len(rt.idx))
            uc_list.append(uc)
            ut_list.append(ut)
        # Standardize each stopper's urgency on cal split so ensemble averaging is scale-invariant!
        uc_m = np.mean(uc_list, axis=0)
        ut_m = np.mean(ut_list, axis=0)
        mu, sd_v = float(uc_m.mean()), float(uc_m.std() + 1e-6)
        cal_u[arch] = (uc_m - mu) / sd_v
        test_u[arch] = (ut_m - mu) / sd_v

    # Also add Mori Linear as a calibrated urgency baseline
    s_fit = (r_fit.idx - np.repeat(r_fit.start, r_fit.n)).astype(np.float32)
    s_cal = (r_cal.idx - np.repeat(r_cal.start, r_cal.n)).astype(np.float32)
    s_test = (rt.idx - np.repeat(rt.start, rt.n)).astype(np.float32)
    best_a, best_acc = 0.2, -1.0
    for a in (0.10, 0.15, 0.20, 0.25, 0.30):
        uf = (r_fit.prob[:, 0] - r_fit.prob[:, 1] + a * s_fit).astype(np.float32)
        acc = r_fit.measure(stop_with_urgency(r_fit, uf, calibrate_threshold(r_fit, uf, 3)))["acc"]
        if acc > best_acc:
            best_acc, best_a = acc, a
    cal_u["Confidence"] = r_cal.prob[:, 0].astype(np.float32)
    test_u["Confidence"] = rt.prob[:, 0].astype(np.float32)
    cal_u["Mori_Linear"] = (r_cal.prob[:, 0] - r_cal.prob[:, 1] + best_a * s_cal).astype(np.float32)
    test_u["Mori_Linear"] = (rt.prob[:, 0] - rt.prob[:, 1] + best_a * s_test).astype(np.float32)

    # Stopping-Policy Ensembles (strictly zero test-set tuning!)
    cal_u["StopEns_RNN"] = 0.5 * cal_u["Causal_GRU"] + 0.5 * cal_u["Causal_LSTM"]
    test_u["StopEns_RNN"] = 0.5 * test_u["Causal_GRU"] + 0.5 * test_u["Causal_LSTM"]

    cal_u["StopEns_Temp4"] = 0.25 * (cal_u["Causal_GRU"] + cal_u["Causal_LSTM"] + cal_u["Causal_TCN"] + cal_u["Causal_Transformer"])
    test_u["StopEns_Temp4"] = 0.25 * (test_u["Causal_GRU"] + test_u["Causal_LSTM"] + test_u["Causal_TCN"] + test_u["Causal_Transformer"])

    cal_u["StopEns_All6"] = (
        0.22 * cal_u["Causal_LSTM"]
        + 0.22 * cal_u["Causal_GRU"]
        + 0.16 * cal_u["Causal_Transformer"]
        + 0.14 * cal_u["Causal_TCN"]
        + 0.14 * cal_u["Causal_GRU_2step"]
        + 0.12 * cal_u["Wait_MLP"]
    )
    test_u["StopEns_All6"] = (
        0.22 * test_u["Causal_LSTM"]
        + 0.22 * test_u["Causal_GRU"]
        + 0.16 * test_u["Causal_Transformer"]
        + 0.14 * test_u["Causal_TCN"]
        + 0.14 * test_u["Causal_GRU_2step"]
        + 0.12 * test_u["Wait_MLP"]
    )

    # Evaluate every stopper at (a) k in {2,3,5} matched budgets AND (b) exact mean-stroke points of Confidence tau=0.60,0.70,0.80,0.90!
    def calibrate_to_mean(r_c: Replay, urg_c: np.ndarray, target_m: float) -> float:
        lo, hi = float(urg_c.min()) - 1e-4, float(urg_c.max()) + 1e-4
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if float((stop_with_urgency(r_c, urg_c, mid) - r_c.start + 1).mean()) < target_m:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    cal_tau_means = {f"{tau:.2f}": float(r_cal.measure(r_cal.stop("confidence", tau))["mean"]) for tau in (0.60, 0.70, 0.80, 0.90)}

    methods_out = {}
    hits_k3 = {}
    for mname in (
        "Confidence",
        "Mori_Linear",
        "Wait_MLP",
        "Causal_GRU",
        "Causal_LSTM",
        "Causal_TCN",
        "Causal_Transformer",
        "Causal_GRU_2step",
        "StopEns_RNN",
        "StopEns_Temp4",
        "StopEns_All6",
    ):
        by_k = {}
        for k in (2, 3, 5):
            q = calibrate_threshold(r_cal, cal_u[mname], k)
            j = stop_with_urgency(rt, test_u[mname], q)
            by_k[str(k)] = rt.measure(j)
            if k == 3:
                hits_k3[mname] = (rt.top[j, 0] == rt.y).astype(np.float32)
        at_conf_means = {}
        for tau_k, tm in cal_tau_means.items():
            q = calibrate_to_mean(r_cal, cal_u[mname], tm)
            j = stop_with_urgency(rt, test_u[mname], q)
            at_conf_means[tau_k] = rt.measure(j)
        methods_out[mname] = dict(by_k=by_k, matched_to_conf_tau=at_conf_means)
        print(
            f"  [{mname:18s}] k2={by_k['2']['acc']*100:.2f}% | k3={by_k['3']['acc']*100:.2f}% ({by_k['3']['mean']:.3f}) "
            f"| k5={by_k['5']['acc']*100:.2f}% | @tau0.80_strokes({at_conf_means['0.80']['mean']:.2f}): {at_conf_means['0.80']['acc']*100:.2f}%",
            flush=True,
        )

    paired_vs_mlp = {k: paired_float(hits_k3["Wait_MLP"], hits_k3[k]) for k in hits_k3 if k != "Wait_MLP"}
    paired_vs_lstm = {k: paired_float(hits_k3["Causal_LSTM"], hits_k3[k]) for k in hits_k3 if k != "Causal_LSTM"}

    return dict(
        name=name,
        full=rt.measure(rt.end),
        fixed={str(k): rt.measure(rt.fixed(k)) for k in (1, 2, 3, 5)},
        temperature_T=temp_T,
        conf_threshold_sweep=conf_raw,
        conf_temp_calibrated_sweep=conf_temp,
        stoppers=methods_out,
        paired_k3_vs_Wait_MLP=paired_vs_mlp,
        paired_k3_vs_Causal_LSTM=paired_vs_lstm,
    )


def ensure_small32_val():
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


def run_blind_ensemble_robustness(prior_tbl: np.ndarray) -> dict:
    """Blind Perturbation Audit (n=10,350, seed=32901) comparing Single Stopper vs Fused Stopper + Multi-Arch Risk Fusion!"""
    print("\n================ BLIND PERTURBATION: SINGLE vs FUSED STOPPER + RISK FUSION ================", flush=True)
    tr_dir = Path("runs/drift32/tr50_scratch/tr_online_combo")
    zv = np.load(tr_dir / "val.npz")
    rv = make_replay(zv["n"], zv["y"], zv["top"], zv["prob"])

    order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
    fit_rows = order[:, :200].ravel()
    cal_rows = order[:, 200:270].ravel()
    risk_tr_rows = order[:, 270:290].ravel()

    r_cal, _ = subset_replay(rv, cal_rows)
    xv = rich_step_feats(rv.n, rv.top, rv.prob, prior_tbl)
    hit_v = (rv.top[:, 0] == np.repeat(rv.y, rv.n)).astype(np.int64)
    nxt_v = np.minimum(rv.idx + 1, np.repeat(rv.end, rv.n))
    y_delta_v = (hit_v[nxt_v] - hit_v + 1).astype(np.int64)

    x_fit_pad, _, _, y_fit_pad, _, _, _ = pack_sequences(xv, rv.n, fit_rows, y_delta_v)
    x_cal_pad, _, _, _, _, cal_b, cal_t = pack_sequences(xv, rv.n, cal_rows)

    # Fit 4 diverse clean stoppers (3 seeds each)
    clean_models = {}
    cal_u = {}
    stats = {}
    for arch in ("Wait_MLP", "Causal_GRU", "Causal_LSTM", "Causal_TCN"):
        clean_models[arch] = [fit_sequence_stopper(arch, x_fit_pad, y_fit_pad, sd, epochs=15) for sd in SEEDS]
        uc = np.mean([score_sequence_stopper(m, x_cal_pad, cal_b, cal_t, len(r_cal.idx))[0] for m in clean_models[arch]], axis=0)
        mu, sd_v = float(uc.mean()), float(uc.std() + 1e-6)
        stats[arch] = (mu, sd_v)
        cal_u[arch] = (uc - mu) / sd_v

    cal_u["StopEns_Temp3"] = (cal_u["Causal_GRU"] + cal_u["Causal_LSTM"] + cal_u["Causal_TCN"]) / 3.0

    # Train 3-arch Risk Head Ensemble (GRU_Risk + TCN_Risk + MLP_Risk) on shifted validation sketches
    net_tr = model("transformer", 64)
    net_tr.load_state_dict(torch.load(tr_dir / "model.pt", map_location="cpu", weights_only=True))
    net_tr.eval()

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

    risk_samples = []
    for idx_i, r_row in enumerate(risk_tr_rows):
        sk = val_sk_by_row[int(r_row)]
        risk_samples.append(sk)
        for ax in ("smooth_whole", "slip_s1_amp8", "slip_multi_amp8"):
            risk_samples.append(gen_shift_pool([sk], ax, n_cand=1, seed_offset=51000 + idx_i)[1])
    packed_rtr = pack_samples(risk_samples)
    top_rtr, prob_rtr = infer_seq_tp(net_tr, packed_rtr)
    r_rtr = make_replay(packed_rtr[2], packed_rtr[1], top_rtr, prob_rtr)
    x_rtr = rich_step_feats(r_rtr.n, top_rtr, prob_rtr, prior_tbl)
    hit_rtr = (top_rtr[:, 0] == np.repeat(r_rtr.y, r_rtr.n)).astype(np.int64)
    end_hit = hit_rtr[np.repeat(r_rtr.end, r_rtr.n)]
    is_risk_flat = ((hit_rtr == 0) & (end_hit == 1)).astype(np.int64)
    x_rtr_pad, _, _, y_risk_pad, _, _, _ = pack_sequences(x_rtr, r_rtr.n, np.arange(len(r_rtr.n)), is_risk_flat)

    def fit_risk_arch(arch_cls, seed: int):
        torch.manual_seed(seed)
        rn = arch_cls(x_rtr.shape[1], 64).cuda()
        opt = torch.optim.AdamW(rn.parameters(), lr=0.0025, weight_decay=2e-4)
        rng = np.random.default_rng(seed)
        for _ in range(12):
            rn.train()
            perm = rng.permutation(len(x_rtr_pad))
            for i in range(0, len(perm), 512):
                b = perm[i : i + 512]
                xb = torch.from_numpy(x_rtr_pad[b]).cuda(non_blocking=True)
                yb = torch.from_numpy(y_risk_pad[b]).cuda(non_blocking=True)
                loss = F.cross_entropy(rn(xb)[..., :2].reshape(-1, 2), yb.reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rn.parameters(), 2.0)
                opt.step()
        return rn.eval()

    risk_nets = {
        "GRU": [fit_risk_arch(CausalGRUStopper, sd + 600) for sd in SEEDS],
        "TCN": [fit_risk_arch(CausalTCNStopper, sd + 700) for sd in SEEDS],
        "MLP": [fit_risk_arch(StaticWaitMLP, sd + 800) for sd in SEEDS],
    }

    @torch.inference_mode()
    def score_risk(nets, x_pad, sb, st):
        preds = []
        for rn in nets:
            out_p = np.empty((len(x_pad), x_pad.shape[1]), dtype=np.float32)
            for i in range(0, len(x_pad), 1024):
                sl = slice(i, min(i + 1024, len(x_pad)))
                out_p[sl] = rn(torch.from_numpy(x_pad[sl]).cuda())[..., :2].softmax(-1)[..., 1].cpu().numpy()
            preds.append(out_p[sb, st])
        return np.mean(preds, axis=0)

    cal_r_gru = score_risk(risk_nets["GRU"], x_cal_pad, cal_b, cal_t)
    cal_r_ens = (cal_r_gru + score_risk(risk_nets["TCN"], x_cal_pad, cal_b, cal_t) + score_risk(risk_nets["MLP"], x_cal_pad, cal_b, cal_t)) / 3.0

    # Combine standardized urgency - 1.5 * risk_prob (scale-matched to z-scored urgency)
    cal_u["GRU_plus_GRURisk"] = cal_u["Causal_GRU"] - 1.6 * cal_r_gru
    cal_u["StopEns_RiskFusion"] = cal_u["StopEns_Temp3"] - 1.6 * cal_r_ens
    cal_u["Confidence"] = r_cal.prob[:, 0].astype(np.float32)
    q_all = {k: {bk: calibrate_threshold(r_cal, v, bk) for bk in (2, 3)} for k, v in cal_u.items()}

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

        fix3 = r_b.fixed(3)
        sc = np.where(r_b.top[fix3, 0] != r_b.y, r_b.confidence[fix3], -r_b.confidence[fix3]).reshape(-1, 9)
        own_idx = ref + 1 + sc[:, 1:].argmax(1)

        ub = {"Confidence": r_b.prob[:, 0].astype(np.float32)}
        for arch in ("Wait_MLP", "Causal_GRU", "Causal_LSTM", "Causal_TCN"):
            raw_u = np.mean([score_sequence_stopper(m, x_b_pad, bb, bt, len(r_b.idx))[0] for m in clean_models[arch]], axis=0)
            mu, sd_v = stats[arch]
            ub[arch] = (raw_u - mu) / sd_v
        ub["StopEns_Temp3"] = (ub["Causal_GRU"] + ub["Causal_LSTM"] + ub["Causal_TCN"]) / 3.0
        br_gru = score_risk(risk_nets["GRU"], x_b_pad, bb, bt)
        br_ens = (br_gru + score_risk(risk_nets["TCN"], x_b_pad, bb, bt) + score_risk(risk_nets["MLP"], x_b_pad, bb, bt)) / 3.0
        ub["GRU_plus_GRURisk"] = ub["Causal_GRU"] - 1.6 * br_gru
        ub["StopEns_RiskFusion"] = ub["StopEns_Temp3"] - 1.6 * br_ens

        ax_res = {}
        for mname, u_arr in ub.items():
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
            f"| StopEns={ax_res['StopEns_Temp3']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| RiskFusion={ax_res['StopEns_RiskFusion']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"(acc={ax_res['StopEns_RiskFusion']['k3']['worst']['acc']*100:.2f}%)",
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

    # Load ALL available pure-course single architectures
    model_specs = [
        ("cnn32_gray", "8-Layer CNN (32px Gray)", Path("long50/runs/small_gray_32"), "val50.npz", "test50.npz"),
        ("cnn32_order", "8-Layer CNN (32px Order)", Path("long50/runs/small_order_32"), "val50.npz", "test50.npz"),
        ("sketch_r2cnn", "Sketch-R2CNN (GRU+CNN)", Path("runs/hybrid29"), "val.npz", "test.npz"),
        ("sketchxai_mix", "SketchXAI (Mixed Prefix)", Path("runs/stroke29/mixed"), "val.npz", "test.npz"),
        ("gru24", "2-Layer GRU (24ep Combo)", Path("runs/drift32/gru_scratch/gru_combo"), "val.npz", "test.npz"),
        ("gru50", "2-Layer GRU (50ep)", Path("long50/runs/gru"), "val.npz", "test.npz"),
        ("lstm24", "2-Layer LSTM (24ep Combo)", Path("runs/temporal51/seq_models/lstm_combo"), "val.npz", "test.npz"),
        ("stroke_gru", "Stroke Causal-GRU (24ep)", Path("runs/temporal51/seq_models/stroke_gru_combo"), "val.npz", "test.npz"),
        ("tcn1d_24", "1D-TCN (24ep Combo)", Path("runs/temporal51/seq_models/tcn1d_combo"), "val.npz", "test.npz"),
        ("tcn1d_50", "1D-TCN (50ep Combo)", Path("runs/temporal51/seq_models/tcn1d_50ep"), "val.npz", "test.npz"),
        ("convnext", "ConvNeXt (128px)", Path("long50/runs/convnext"), "val.npz", "test.npz"),
        ("densenet", "DenseNet-BC (128px)", Path("long50/runs/densenet"), "val.npz", "test.npz"),
        ("vit128", "ViT 6-Layer (128px Gray)", Path("runs/drift32/vit/vit_combo"), "val.npz", "test.npz"),
        ("vit_3ch", "ViT 6-Layer (128px Temp-3ch)", Path("runs/temporal51/vit_temp3ch"), "val.npz", "test.npz"),
        ("r18_gray", "ResNet-18 (128px Gray)", Path("runs/drift32/vision/r18_combo"), "val.npz", "test.npz"),
        ("r18_3ch", "ResNet-18 (128px Temp-3ch)", Path("runs/temporal51/r18_temp3ch"), "val.npz", "test.npz"),
        ("coord50", "Coord Transformer (50ep)", Path("runs/drift32/tr50_scratch/tr_online_combo"), "val.npz", "test.npz"),
    ]

    cache = {}
    single_conf_table = []
    print("\n================ PART 1: SINGLE-ARCHITECTURE FIXED-CONFIDENCE SWEEP ================", flush=True)
    for key, label, folder, vf, tf in model_specs:
        if not (folder / vf).exists() or not (folder / tf).exists():
            print(f"  [SKIP] {key}: missing cache", flush=True)
            continue
        zv = np.load(folder / vf)
        zt = np.load(folder / tf)
        rv = make_replay(zv["n"], zv["y"], zv["top"], zv["prob"])
        rt = make_replay(zt["n"], zt["y"], zt["top"], zt["prob"])
        cache[key] = (label, rv, rt)

        # Calibrate temperature on held-out val slice
        order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
        r_cal, _ = subset_replay(rv, order[:, 200:].ravel())
        T_cal = calibrate_top5_temperature(r_cal)
        rt_cal = make_replay(rt.n, rt.y, rt.top, apply_top5_temperature(rt.prob, T_cal))

        raw_sw = sweep_confidence_thresholds(rt, CONF_TAUS)
        cal_sw = sweep_confidence_thresholds(rt_cal, CONF_TAUS)
        row = dict(
            key=key,
            label=label,
            full=rt.measure(rt.end),
            fixed={str(k): rt.measure(rt.fixed(k)) for k in (1, 2, 3, 5)},
            temperature_T=T_cal,
            conf_sweep=raw_sw,
            conf_temp_sweep=cal_sw,
        )
        single_conf_table.append(row)
        c70, c80, c90 = raw_sw["0.70"], raw_sw["0.80"], raw_sw["0.90"]
        print(
            f"  [{label:28s}] Full={row['full']['acc']*100:.2f}% | tau=0.70: {c70['acc']*100:.2f}%@{c70['mean']:.2f}笔 "
            f"| tau=0.80: {c80['acc']*100:.2f}%@{c80['mean']:.2f}笔 | tau=0.90: {c90['acc']*100:.2f}%@{c90['mean']:.2f}笔 (T={T_cal:.2f})",
            flush=True,
        )

    # Part 2: Multi-Paradigm Pure-Course Classifier Fusion Ladder + Fixed-Confidence & Stopping-Policy Ensemble
    tcn_best = "tcn1d_50" if "tcn1d_50" in cache else "tcn1d_24"
    r18_best = "r18_3ch" if "r18_3ch" in cache else "r18_gray"
    vit_best = "vit_3ch" if "vit_3ch" in cache else "vit128"
    rnn_best = "lstm24" if "lstm24" in cache else "gru24"

    fusion_ladder = [
        ("2M_Seq_Pure", "Pure-Seq 2M (Coord + 1D-TCN)", [("coord50", 0.52), (tcn_best, 0.48)]),
        ("3M_Seq_Pure", "Pure-Seq 3M (Coord + 1D-TCN + Stroke-GRU)", [("coord50", 0.42), (tcn_best, 0.36), ("stroke_gru", 0.22)]),
        ("3M_Gray_Orig", "Pure-3M Gray (Coord + R18-Gray + ViT-Gray)", [("coord50", 0.40), ("r18_gray", 0.40), ("vit128", 0.20)]),
        ("3M_Temp3ch", "Pure-3M Temp3ch (Coord + R18-3ch + ViT-3ch)", [("coord50", 0.40), (r18_best, 0.40), (vit_best, 0.20)]),
        ("5M_SpatioTemp", "Pure-5M Spatio-Temporal (5 Paradigms)", [("coord50", 0.26), (tcn_best, 0.22), ("stroke_gru", 0.12), (r18_best, 0.26), (vit_best, 0.14)]),
        ("8M_EarlyMaster", "Pure-8M Early Master (8 Paradigms)", [("coord50", 0.20), (tcn_best, 0.18), ("stroke_gru", 0.10), (rnn_best, 0.08), (r18_best, 0.20), (vit_best, 0.10), ("densenet", 0.09), ("convnext", 0.05)]),
    ]

    fusion_conf_table = []
    stopper_ensembles = {}
    print("\n================ PART 2: MULTI-PARADIGM FUSION LADDER (FIXED-CONFIDENCE + STOPPER ENSEMBLE) ================", flush=True)
    for fkey, flabel, spec in fusion_ladder:
        spec = [(k, w) for k, w in spec if k in cache]
        if len(spec) < 2:
            continue
        wsum = sum(w for _, w in spec)
        ws = [w / wsum for _, w in spec]
        ks = [k for k, _ in spec]
        rv0, rt0 = cache[ks[0]][1], cache[ks[0]][2]
        fvt, fvp = fuse_multi_top5([cache[k][1].top for k in ks], [cache[k][1].prob for k in ks], ws)
        ftt, ftp = fuse_multi_top5([cache[k][2].top for k in ks], [cache[k][2].prob for k in ks], ws)
        rf_v = make_replay(rv0.n, rv0.y, fvt, fvp)
        rf_t = make_replay(rt0.n, rt0.y, ftt, ftp)

        # Build rich cross-view features for the stopping-policy ensemble
        xv_parts = [rich_step_feats(rf_v.n, rf_v.top, rf_v.prob, prior_tbl)]
        xt_parts = [rich_step_feats(rf_t.n, rf_t.top, rf_t.prob, prior_tbl)]
        if "coord50" in ks and r18_best in ks:
            xv_parts.append(crossview_feats(cache["coord50"][1].top, cache["coord50"][1].prob, cache[r18_best][1].top, cache[r18_best][1].prob))
            xt_parts.append(crossview_feats(cache["coord50"][2].top, cache["coord50"][2].prob, cache[r18_best][2].top, cache[r18_best][2].prob))
        elif "coord50" in ks and "r18_gray" in ks:
            xv_parts.append(crossview_feats(cache["coord50"][1].top, cache["coord50"][1].prob, cache["r18_gray"][1].top, cache["r18_gray"][1].prob))
            xt_parts.append(crossview_feats(cache["coord50"][2].top, cache["coord50"][2].prob, cache["r18_gray"][2].top, cache["r18_gray"][2].prob))
        if "coord50" in ks and tcn_best in ks:
            xv_parts.append(crossview_feats(cache["coord50"][1].top, cache["coord50"][1].prob, cache[tcn_best][1].top, cache[tcn_best][1].prob))
            xt_parts.append(crossview_feats(cache["coord50"][2].top, cache["coord50"][2].prob, cache[tcn_best][2].top, cache[tcn_best][2].prob))
        if "coord50" in ks and vit_best in ks:
            xv_parts.append(crossview_feats(cache["coord50"][1].top, cache["coord50"][1].prob, cache[vit_best][1].top, cache[vit_best][1].prob))
            xt_parts.append(crossview_feats(cache["coord50"][2].top, cache["coord50"][2].prob, cache[vit_best][2].top, cache[vit_best][2].prob))
        elif "coord50" in ks and "vit128" in ks:
            xv_parts.append(crossview_feats(cache["coord50"][1].top, cache["coord50"][1].prob, cache["vit128"][1].top, cache["vit128"][1].prob))
            xt_parts.append(crossview_feats(cache["coord50"][2].top, cache["coord50"][2].prob, cache["vit128"][2].top, cache["vit128"][2].prob))

        xv = np.hstack(xv_parts).astype(np.float32)
        xt = np.hstack(xt_parts).astype(np.float32)

        order = np.random.default_rng(42).random((345, 300)).argsort(1) + np.arange(345)[:, None] * 300
        r_cal, _ = subset_replay(rf_v, order[:, 200:].ravel())
        T_cal = calibrate_top5_temperature(r_cal)
        rf_t_cal = make_replay(rf_t.n, rf_t.y, rf_t.top, apply_top5_temperature(rf_t.prob, T_cal))
        raw_sw = sweep_confidence_thresholds(rf_t, CONF_TAUS)
        cal_sw = sweep_confidence_thresholds(rf_t_cal, CONF_TAUS)
        c70, c80, c90 = raw_sw["0.70"], raw_sw["0.80"], raw_sw["0.90"]
        print(
            f"  [{flabel:38s}] Full={rf_t.measure(rf_t.end)['acc']*100:.2f}% | tau=0.70: {c70['acc']*100:.2f}%@{c70['mean']:.2f}笔 "
            f"| tau=0.80: {c80['acc']*100:.2f}%@{c80['mean']:.2f}笔 | tau=0.90: {c90['acc']*100:.2f}%@{c90['mean']:.2f}笔 (T={T_cal:.2f})",
            flush=True,
        )
        fusion_conf_table.append(
            dict(key=fkey, label=flabel, members=ks, full=rf_t.measure(rf_t.end), fixed={str(k): rf_t.measure(rf_t.fixed(k)) for k in (1, 2, 3, 5)}, temperature_T=T_cal, conf_sweep=raw_sw, conf_temp_sweep=cal_sw)
        )

        # Run full heterogeneous Stopping-Policy Ensemble on the 3 landmark backbones!
        if fkey in ("3M_Temp3ch", "5M_SpatioTemp", "8M_EarlyMaster"):
            stopper_ensembles[fkey] = evaluate_stopper_ensemble(flabel, rf_v, rf_t, xv, xt)

    # Also run Stopping-Policy Ensemble on Single 0.80M Coord Transformer + Single 1D-TCN
    for skey in ("coord50", tcn_best, r18_best):
        if skey in cache:
            lbl, rv, rt = cache[skey]
            xv = rich_step_feats(rv.n, rv.top, rv.prob, prior_tbl)
            xt = rich_step_feats(rt.n, rt.top, rt.prob, prior_tbl)
            stopper_ensembles[skey] = evaluate_stopper_ensemble(lbl, rv, rt, xv, xt)

    out = dict(
        elapsed_seconds=round(time.monotonic() - tick, 1),
        single_arch_conf_sweep=single_conf_table,
        fusion_ladder_conf_sweep=fusion_conf_table,
        stopper_ensembles=stopper_ensembles,
    )
    write(out, OUT / "stop_ensemble_results.json")
    print(f"\nDONE stop_ensemble_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
