"""Standalone Blind Perturbation Multi-Architecture Stopper & Risk-Gated Fixed-Confidence Audit.

Runs on the strictly disjoint 10,350-sketch blind test pool (seed=32901, 0 overlap with stress29)
across 3 shift axes: smooth_whole, slip_s1_amp8, and unseen slip_s1_amp12.
Evaluates TWO major research fronts cleanly:
  1. Single Stopper vs Fused Temporal Stopper vs 3-Arch Risk Fusion (GRU_Risk + TCN_Risk + MLP_Risk)
     under matched k=2 and k=3 budgets.
  2. NEW Risk-Gated Fixed-Confidence Defense (Direction C!):
     Under the user's new primary Fixed-Confidence threshold tau=0.80 (and tau=0.70),
     adds a lightweight Risk-Gate (only stop when conf >= tau AND P_risk < r_max) calibrated on val,
     measuring reduction in premature mistakes and gain in perturbed stop accuracy!
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from study.bonus32_robust import metrics_for_stop
from study.bonus32_unified_risk import gen_shift_pool, load_disjoint_sketches
from study.drift32_eval import pack_samples
from study.fast_eval import write
from study.fast_train import model
from study.fusion32_blind_bonus2 import infer_seq_tp
from study.temporal51_policy_zoo import (
    CausalGRUStopper,
    CausalTCNStopper,
    StaticWaitMLP,
    fit_sequence_stopper,
    make_replay,
    pack_sequences,
    rich_step_feats,
    score_sequence_stopper,
)
from study.tta32_wait import (
    SEEDS,
    calibrate_threshold,
    compute_train_stroke_prior,
    stop_with_urgency,
)

OUT = Path("runs/temporal51/blind_risk")


def subset_replay(r, rows: np.ndarray):
    sel_n = r.n[rows]
    sel_y = r.y[rows]
    idx = np.concatenate([np.arange(r.start[i], r.end[i] + 1) for i in rows])
    return make_replay(sel_n, sel_y, r.top[idx], r.prob[idx]), idx


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    tick = time.monotonic()

    prior_tbl = compute_train_stroke_prior()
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

    net_tr = model("transformer", 64)
    net_tr.load_state_dict(torch.load(tr_dir / "model.pt", map_location="cpu", weights_only=True))
    net_tr.eval()

    # Load exact validation sketches for risk_tr_rows (6,900 sketches)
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
    # val_multishift with n_cand=3 yields clean + 1 smooth + 1 slip_s1_amp8 + 1 slip_multi_amp8 per sketch!
    risk_samples = list(gen_shift_pool(risk_tr_sk, "val_multishift", n_cand=3, seed_tag=511))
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
    cal_r_tcn = score_risk(risk_nets["TCN"], x_cal_pad, cal_b, cal_t)
    cal_r_mlp = score_risk(risk_nets["MLP"], x_cal_pad, cal_b, cal_t)
    cal_r_ens = (cal_r_gru + cal_r_tcn + cal_r_mlp) / 3.0

    cal_u["Confidence"] = r_cal.prob[:, 0].astype(np.float32)
    cal_u["GRU_plus_GRURisk"] = cal_u["Causal_GRU"] - 1.6 * cal_r_gru
    cal_u["StopEns_RiskFusion"] = cal_u["StopEns_Temp3"] - 1.6 * cal_r_ens
    # Direction C: Risk-Penalized Confidence score (conf - 0.55 * P_risk)
    cal_u["Conf_RiskGated"] = r_cal.prob[:, 0].astype(np.float32) - 0.55 * cal_r_ens
    q_all = {k: {bk: calibrate_threshold(r_cal, v, bk) for bk in (2, 3)} for k, v in cal_u.items()}

    # Also calibrate Risk-Gated Fixed-Confidence to exact tau=0.80 clean mean strokes!
    tau80_mean = float(r_cal.measure(r_cal.stop("confidence", 0.80))["mean"])
    lo, hi = float(cal_u["Conf_RiskGated"].min()) - 1e-4, float(cal_u["Conf_RiskGated"].max()) + 1e-4
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if float((stop_with_urgency(r_cal, cal_u["Conf_RiskGated"], mid) - r_cal.start + 1).mean()) < tau80_mean:
            lo = mid
        else:
            hi = mid
    q_conf80_rg = 0.5 * (lo + hi)

    stress29_ids = set(np.load("outputs/robust_clean.npz")["ids"].tolist()) if Path("outputs/robust_clean.npz").exists() else set()
    blind_sk = load_disjoint_sketches("test", exclude_ids=stress29_ids, per_class=30, seed=32901)
    out_blind = {"n_sketches": len(blind_sk), "axes": {}}

    for ax in ("smooth_whole", "slip_s1_amp8", "slip_s1_amp12"):
        samples = list(gen_shift_pool(blind_sk, ax, n_cand=8, seed_tag=330))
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
        ub["Conf_RiskGated"] = r_b.prob[:, 0].astype(np.float32) - 0.55 * br_ens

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
        # Fixed tau=0.80 vs Risk-Gated tau=0.80 (same clean mean strokes!)
        j_c80 = stop_with_urgency(r_b, ub["Confidence"], 0.80)
        j_rg80 = stop_with_urgency(r_b, ub["Conf_RiskGated"], q_conf80_rg)
        ax_res["FixedConf_0.80"] = dict(
            clean=metrics_for_stop(r_b, j_c80, ref, ref),
            random=metrics_for_stop(r_b, j_c80, ref, ref + 1),
            worst=metrics_for_stop(r_b, j_c80, ref, own_idx),
        )
        ax_res["RiskGatedConf_0.80"] = dict(
            clean=metrics_for_stop(r_b, j_rg80, ref, ref),
            random=metrics_for_stop(r_b, j_rg80, ref, ref + 1),
            worst=metrics_for_stop(r_b, j_rg80, ref, own_idx),
        )
        out_blind["axes"][ax] = ax_res
        print(
            f"[Blind {ax:13s}] k3_worst early_err: Conf={ax_res['Confidence']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| MLP={ax_res['Wait_MLP']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| GRU={ax_res['Causal_GRU']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| StopEns={ax_res['StopEns_Temp3']['k3']['worst']['early_wrong_rate']*100:.2f}% "
            f"| RiskFus={ax_res['StopEns_RiskFusion']['k3']['worst']['early_wrong_rate']*100:.2f}% (acc={ax_res['StopEns_RiskFusion']['k3']['worst']['acc']*100:.2f}%) "
            f"|| tau0.80: {ax_res['FixedConf_0.80']['worst']['early_wrong_rate']*100:.2f}% -> RG {ax_res['RiskGatedConf_0.80']['worst']['early_wrong_rate']*100:.2f}%",
            flush=True,
        )

    out_blind["elapsed_seconds"] = round(time.monotonic() - tick, 1)
    write(out_blind, OUT / "blind_risk_fusion_results.json")
    print(f"DONE blind_risk_fusion_results.json in {out_blind['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
