"""Aggregate paper_bench results, compute paired 95% CIs, and plot sample-efficiency curves."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "ours_convnext": "Ours-Vision (ConvNeXt-T + 3ch时空笔序 + drift32)",
    "ours_r50": "Ours-Vision (ResNet-50 + 3ch时空笔序 + drift32)",
    "ours_dual_r50": "Ours-Dual (Ours-R50 + 0.8M Coord)",
    "ours_dual_cnx": "Ours-Dual (Ours-ConvNeXt + 0.8M Coord)",
    "vanilla_r50": "Vanilla ResNet-50 (IN-V2, 灰度对照)",
    "sketch_r2cnn": "Sketch-R2CNN (TVCG'20, BiLSTM+8chNLR+R50 IN-V2)",
    "sketchxai_base": "SketchXAI-Base (CVPR'23, ViT-B IN-21k)",
    "sketchxai_tiny": "SketchXAI-Tiny (CVPR'23, ViT-T IN-21k)",
    "ours_coord": "Ours-Coord (0.80M, 从零 + drift32)",
    "sketchanet": "Sketch-a-Net (IJCV'17, 从零)",
}

COLORS = {
    "ours_convnext": "#C63D2F",
    "ours_r50": "#E67E22",
    "ours_dual_cnx": "#7B1FA2",
    "ours_dual_r50": "#AD1457",
    "vanilla_r50": "#607D8B",
    "sketch_r2cnn": "#1F77B4",
    "sketchxai_base": "#2E7D32",
    "sketchxai_tiny": "#66BB6A",
    "ours_coord": "#D4A017",
    "sketchanet": "#795548",
}

MARKERS = {
    "ours_convnext": "o",
    "ours_r50": "s",
    "ours_dual_cnx": "D",
    "ours_dual_r50": "^",
    "vanilla_r50": "P",
    "sketch_r2cnn": "v",
    "sketchxai_base": "X",
    "sketchxai_tiny": "x",
    "ours_coord": "*",
    "sketchanet": "+",
}


def paired_diff(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict:
    d = (pred_a == y).astype(np.float64) - (pred_b == y).astype(np.float64)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n))
    return dict(
        delta_pp=round(mean * 100.0, 3),
        ci95_pp=[round((mean - 1.96 * se) * 100.0, 3), round((mean + 1.96 * se) * 100.0, 3)],
        gained=int((d > 0).sum()),
        lost=int((d < 0).sum()),
        net=int((d > 0).sum() - (d < 0).sum()),
    )


def load_all(res_root: Path):
    data: dict[str, dict[int, dict]] = {}
    preds: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for mdir in sorted(res_root.iterdir()):
        if not mdir.is_dir():
            continue
        mname = mdir.name
        for bdir in sorted(mdir.iterdir()):
            rp = bdir / "result.json"
            if not rp.exists():
                continue
            r = json.loads(rp.read_text(encoding="utf-8"))
            n_cls = int(r["n_per_class"])
            data.setdefault(mname, {})[n_cls] = r
            npz = bdir / "test_top5.npz"
            if npz.exists():
                with np.load(npz) as z:
                    preds[(mname, n_cls)] = (z["ids"], z["y"], z["top"], z["prob"].astype(np.float32))
    return data, preds


def compute_dual(preds, vis_name: str, coord_name: str, budgets: list[int], w_vis: float = 0.65):
    dual = {}
    for b in budgets:
        if (vis_name, b) not in preds or (coord_name, b) not in preds:
            continue
        ids1, y1, top1, prob1 = preds[(vis_name, b)]
        ids2, y2, top2, prob2 = preds[(coord_name, b)]
        assert np.array_equal(ids1, ids2) and np.array_equal(y1, y2)
        n = len(y1)
        scores = np.zeros((n, 345), dtype=np.float32)
        ar = np.arange(n)[:, None]
        scores[ar, top1] += w_vis * prob1
        scores[ar, top2] += (1.0 - w_vis) * prob2
        pred = scores.argmax(axis=1)
        top5 = np.argpartition(-scores, 5, axis=1)[:, :5]
        acc1 = float((pred == y1).mean())
        acc5 = float((top5 == y1[:, None]).any(axis=1).mean())
        dual[b] = dict(top1=acc1, top5=acc5, pred=pred, y=y1)
    return dual


def make_figure(res_root: Path, out_png: Path, out_summary: Path):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    data, preds = load_all(res_root)
    budgets = sorted({b for m in data.values() for b in m.keys()})
    if not budgets:
        raise RuntimeError("No results found to plot.")

    dual_r50 = compute_dual(preds, "ours_r50", "ours_coord", budgets)
    dual_cnx = compute_dual(preds, "ours_convnext", "ours_coord", budgets)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#FAF8F5")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.35, color="#BDBDBD")

    # Panel A: Full-Sketch Top-1 vs Training Sketches per Class (Sample Efficiency Curve)
    ax = axes[0]
    order = [
        "ours_convnext", "ours_r50", "vanilla_r50",
        "sketch_r2cnn", "sketchxai_base", "sketchxai_tiny",
        "ours_coord", "sketchanet",
    ]
    for m in order:
        if m not in data:
            continue
        xs = sorted(data[m].keys())
        ys = [data[m][x]["test"]["top1"] * 100.0 for x in xs]
        lw = 2.8 if m.startswith("ours_") else 2.0
        ls = "-" if m.startswith("ours_") else ("--" if m == "vanilla_r50" else "-.")
        zorder = 5 if m.startswith("ours_") else 3
        ax.plot(xs, ys, label=LABELS.get(m, m), color=COLORS.get(m), marker=MARKERS.get(m, "o"),
                linewidth=lw, linestyle=ls, markersize=7.5, zorder=zorder)
        # Annotate start and end values
        ax.annotate(f"{ys[-1]:.2f}%", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0),
                    fontsize=8.5, fontweight="bold" if m.startswith("ours_") else "normal",
                    color=COLORS.get(m), va="center")

    if dual_cnx:
        xs = sorted(dual_cnx.keys())
        ys = [dual_cnx[x]["top1"] * 100.0 for x in xs]
        ax.plot(xs, ys, label=LABELS["ours_dual_cnx"], color=COLORS["ours_dual_cnx"],
                marker="D", linewidth=2.4, linestyle=":", markersize=6.5, zorder=6)
        ax.annotate(f"{ys[-1]:.2f}%", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 2),
                    fontsize=8.5, fontweight="bold", color=COLORS["ours_dual_cnx"], va="center")

    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([f"{b}\n({b*345/1000:.0f}k)" for b in budgets], fontsize=9.5)
    ax.set_xlim(min(budgets) * 0.85, max(budgets) * 1.42)
    ax.set_xlabel("每类训练草图数（括号内为 345 类总训练量）", fontsize=11, fontweight="bold")
    ax.set_ylabel("完整图测试集 Top-1 准确率（%，n=103,500）", fontsize=11, fontweight="bold")
    ax.set_title("A. 数据量截取拟合曲线：同起点/同数据量下各架构对比", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92, edgecolor="#E0E0E0")

    # Panel B: Direct Net Gain of Ours-Vision-R50 (same backbone!) & Ours-ConvNeXt over Key Baselines across Budgets
    ax2 = axes[1]
    summary = {"budgets": budgets, "table": {}, "paired_gains": {}}
    for m in order:
        if m in data:
            summary["table"][m] = {
                str(b): round(data[m][b]["test"]["top1"] * 100.0, 4) for b in budgets if b in data[m]
            }
    if dual_r50:
        summary["table"]["ours_dual_r50"] = {str(b): round(dual_r50[b]["top1"] * 100.0, 4) for b in dual_r50}
    if dual_cnx:
        summary["table"]["ours_dual_cnx"] = {str(b): round(dual_cnx[b]["top1"] * 100.0, 4) for b in dual_cnx}

    # Plot paired delta of Ours-R50 vs (Vanilla-R50, Sketch-R2CNN, SketchXAI-Base, SketchXAI-Tiny)
    ref_list = [
        ("ours_r50", "vanilla_r50", "Ours-R50 vs Vanilla-R50（同主干净增）", "#607D8B"),
        ("ours_r50", "sketch_r2cnn", "Ours-R50 vs Sketch-R2CNN (TVCG'20)", "#1F77B4"),
        ("ours_r50", "sketchxai_base", "Ours-R50 vs SketchXAI-Base (CVPR'23)", "#2E7D32"),
        ("ours_convnext", "sketch_r2cnn", "Ours-ConvNeXt vs Sketch-R2CNN", "#C63D2F"),
    ]
    x_pos = np.arange(len(budgets))
    width = 0.19
    valid_refs = [r for r in ref_list if r[0] in data and r[1] in data]
    for idx_r, (ma, mb, lab, col) in enumerate(valid_refs):
        deltas, errs = [], []
        summary["paired_gains"][f"{ma}_vs_{mb}"] = {}
        for b in budgets:
            if (ma, b) in preds and (mb, b) in preds:
                _, y, top_a, _ = preds[(ma, b)]
                _, _, top_b, _ = preds[(mb, b)]
                pd = paired_diff(top_a[:, 0], top_b[:, 0], y)
                summary["paired_gains"][f"{ma}_vs_{mb}"][str(b)] = pd
                deltas.append(pd["delta_pp"])
                errs.append((pd["ci95_pp"][1] - pd["ci95_pp"][0]) / 2.0)
            else:
                deltas.append(0.0)
                errs.append(0.0)
        offset = (idx_r - (len(valid_refs) - 1) / 2.0) * width
        bars = ax2.bar(x_pos + offset, deltas, width=width * 0.92, yerr=errs, capsize=2.5,
                       label=lab, color=col, alpha=0.88, edgecolor="#333333", linewidth=0.5)
        for bar, val in zip(bars, deltas):
            va = "bottom" if val >= 0 else "top"
            dy = 0.25 if val >= 0 else -0.25
            ax2.text(bar.get_x() + bar.get_width() / 2.0, val + dy, f"{val:+.1f}",
                     ha="center", va=va, fontsize=7.5, fontweight="bold", color=col)

    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{b}/类" for b in budgets], fontsize=9.5)
    ax2.set_xlabel("每类训练草图数（严格嵌套子集）", fontsize=11, fontweight="bold")
    ax2.set_ylabel("完整图 Top-1 配对净差 Δ（百分点，±95% CI）", fontsize=11, fontweight="bold")
    ax2.set_title("B. 同数据量配对净增（正值 = Ours 领先）", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="best", fontsize=8.0, framealpha=0.92, edgecolor="#E0E0E0")

    fig.suptitle("Quick, Draw! 345 类完整图识别：原论文架构（同官方初始权重）vs 我们的视觉基座数据效率消融",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved figure -> {out_png} and summary -> {out_summary}")


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/paper_bench/results")
    out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/paper_bench/paper_bench_curves.png")
    out_json = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("runs/paper_bench/summary.json")
    make_figure(root, out_png, out_json)
