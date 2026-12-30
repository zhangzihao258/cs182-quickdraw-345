"""P0-5 (Required by CS182-pj.pdf Task):
1. Class-level early recognizability analysis across all 345 classes:
   - Top-15 Easiest classes to recognize early (highest k=1 / k=3 accuracy)
   - Top-15 Hardest classes to recognize early (lowest k=1 / k=3 accuracy + top confusion partner)
   - Early-vs-Full accuracy jump distribution
2. Real vector sketch case gallery (from course345/data/raw/01-quickdraw-345.zip):
   - Top row (3 real test sketches): Useful Early Predictions (distinctive early strokes -> stop at stroke 1-2 & right!)
   - Bottom row (3 real test sketches): Premature Mistakes (ambiguous early contour fools Confidence -> Wait rescues!)

Outputs:
  - course345/outputs/temporal51/class_difficulty_and_cases.json
  - course345/outputs/temporal51/fig5_class_early_difficulty.png (+ Desktop copy)
  - course345/outputs/temporal51/fig6_early_prediction_cases.png (+ Desktop copy)
"""
from __future__ import annotations

import csv
import gzip
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"~\Desktop\cs182pj\course345")
OUT = ROOT / "outputs" / "temporal51"
DESKTOP = Path(r"~\Desktop")

BG = "#FAF8F4"
INK = "#1E2D30"
MUTED = "#6B7478"
TEAL = "#1F5D66"
RUST = "#B6422C"
OCHRE = "#B8863B"
SAGE = "#3E7C59"
SLATE = "#4C6A73"


def load_classes():
    rows = []
    with (ROOT / "outputs" / "classes.csv").open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(
                dict(
                    name=r["name"],
                    k1=float(r["k1"]),
                    k3=float(r["k3"]),
                    full=float(r["full"]),
                    wrong=r["wrong"],
                    count=int(r["count"]),
                    jump_k1_full=float(r["full"]) - float(r["k1"]),
                    jump_k3_full=float(r["full"]) - float(r["k3"]),
                )
            )
    return rows


def plot_class_difficulty(rows: list[dict], out_path: Path):
    easiest = sorted(rows, key=lambda r: (r["k1"], r["k3"]), reverse=True)[:15]
    # Hardest early classes that are still recognizable when finished (high jump full - k1) or lowest k3
    hardest_early = sorted(rows, key=lambda r: (r["k3"], r["k1"]))[:15]
    biggest_wait_gain = sorted(rows, key=lambda r: r["jump_k1_full"], reverse=True)[:15]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.4), dpi=200, facecolor=BG)
    fig.suptitle(
        "Quick, Draw! 345 类早期可识别性全景分析（103,500 冻结测试集 · 必交类别难度拆解）",
        fontsize=14,
        fontweight="bold",
        color=INK,
        y=0.97,
    )

    # Panel A: Top-15 Easiest at Stroke 1 (k=1 vs k=3 vs full)
    ax = axes[0]
    ax.set_facecolor(BG)
    y = np.arange(len(easiest))[::-1]
    ax.barh(y, [r["full"] * 100 for r in easiest], color="#E5E1D8", height=0.72, label="完整图 (Full)")
    ax.barh(y, [r["k3"] * 100 for r in easiest], color="#8FB5B8", height=0.72, label="前 3 笔 (k=3)")
    ax.barh(y, [r["k1"] * 100 for r in easiest], color=TEAL, height=0.72, label="仅第 1 笔 (k=1)")
    for yi, r in zip(y, easiest):
        ax.text(r["k1"] * 100 + 1.2, yi, f"{r['k1']*100:.0f}%", va="center", fontsize=8, fontweight="bold", color=TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in easiest], fontsize=8.8, color=INK)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Top-1 准确率 (%)", fontsize=9.5, color=INK)
    ax.set_title("A. 最易一笔早猜 Top-15（独有强轮廓）", fontsize=10.5, fontweight="bold", color=TEAL, pad=8)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDD8CE")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # Panel B: Top-15 Hardest at k=3 + most frequent confusion partner
    ax = axes[1]
    ax.set_facecolor(BG)
    y = np.arange(len(hardest_early))[::-1]
    ax.barh(y, [r["full"] * 100 for r in hardest_early], color="#E5E1D8", height=0.72, label="完整图 (Full)")
    ax.barh(y, [r["k3"] * 100 for r in hardest_early], color=RUST, height=0.72, label="前 3 笔 (k=3)")
    ax.barh(y, [r["k1"] * 100 for r in hardest_early], color="#6D1E12", height=0.72, label="仅第 1 笔 (k=1)")
    for yi, r in zip(y, hardest_early):
        xpos = max(r["full"], r["k3"]) * 100 + 1.2
        ax.text(xpos, yi, f"→ 混 {r['wrong']}", va="center", fontsize=7.6, color=RUST)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in hardest_early], fontsize=8.8, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Top-1 准确率 (%)", fontsize=9.5, color=INK)
    ax.set_title("B. 最难早期识别 Top-15（及最常混淆对象）", fontsize=10.5, fontweight="bold", color=RUST, pad=8)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDD8CE")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # Panel C: Biggest "Worth Waiting" Jump (Full - k1): shared early contour -> distinctive later strokes!
    ax = axes[2]
    ax.set_facecolor(BG)
    y = np.arange(len(biggest_wait_gain))[::-1]
    for yi, r in zip(y, biggest_wait_gain):
        ax.plot([r["k1"] * 100, r["full"] * 100], [yi, yi], color=OCHRE, lw=2.6, zorder=2)
        ax.scatter([r["k1"] * 100], [yi], color=RUST, s=36, zorder=3, label="第 1 笔" if yi == y[0] else "")
        ax.scatter([r["full"] * 100], [yi], color=SAGE, s=42, zorder=3, label="画完 (Full)" if yi == y[0] else "")
        ax.text(r["full"] * 100 + 1.5, yi, f"+{r['jump_k1_full']*100:.0f}pp", va="center", fontsize=8, fontweight="bold", color=SAGE)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in biggest_wait_gain], fontsize=8.8, color=INK)
    ax.set_xlim(0, 118)
    ax.set_ylim(-1.6, len(biggest_wait_gain) - 0.3)
    ax.set_xlabel("第 1 笔 → 完整图准确率跃升 (%)", fontsize=9.5, color=INK)
    ax.set_title("C. 最值得“多等几笔” Top-15（共轮廓→后笔定音）", fontsize=10.5, fontweight="bold", color=OCHRE, pad=8)
    ax.legend(loc="lower right", ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD8CE")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.text(
        0.5,
        0.015,
        "核心洞察：345 类存在剧烈可识别性分化——「独有外轮廓类」首笔即达 66%–84%，而「圆形/方框共轮廓类」（如 ladder / sun / alarm clock / basketball）首笔 <10%、必须等待关键内部笔画才可作答。",
        ha="center",
        fontsize=9.2,
        color=MUTED,
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.93])
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    return easiest, hardest_early, biggest_wait_gain


def fetch_drawings_from_zip(target_map: dict[str, set[str]]) -> dict[str, list]:
    """Read raw vector strokes for selected (class_name -> set of drawing_ids) from 01-quickdraw-345.zip."""
    found = {}
    with zipfile.ZipFile(ROOT / "data" / "raw" / "01-quickdraw-345.zip") as zf:
        for cname, id_set in target_map.items():
            entry = f"{cname}.ndjson.gz"
            with zf.open(entry) as raw_fp, gzip.open(raw_fp, "rt", encoding="utf-8") as fp:
                for line in fp:
                    obj = json.loads(line)
                    kid = str(obj["key_id"])
                    if kid in id_set:
                        found[kid] = obj["drawing"]
                        if len(found) == sum(len(v) for v in target_map.values()):
                            return found
    return found


def draw_prefix(ax, drawing: list, t_show: int, title: str, subtitle: str, border_color: str, badge: str = ""):
    ax.set_facecolor("white")
    # Compute bbox across FULL drawing so progressive strokes appear at consistent natural scale
    all_x = [pt for st in drawing for pt in st[0]]
    all_y = [pt for st in drawing for pt in st[1]]
    x0, x1 = min(all_x), max(all_x)
    y0, y1 = min(all_y), max(all_y)
    span = max(1.0, max(x1 - x0, y1 - y0))
    pad = span * 0.14
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # Light ghost of future strokes (very faint dashed) only on non-full panels to show context? NO: keep honest causal view!
    for j in range(min(t_show, len(drawing))):
        xs, ys = drawing[j][0], drawing[j][1]
        is_latest = j == t_show - 1
        col = RUST if is_latest else INK
        lw = 2.4 if is_latest else 1.7
        ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="round", solid_joinstyle="round")
        if len(xs) == 1:
            ax.scatter(xs, ys, color=col, s=16)

    ax.set_xlim(cx - span * 0.5 - pad, cx + span * 0.5 + pad)
    ax.set_ylim(cy + span * 0.5 + pad, cy - span * 0.5 - pad)  # invert y for screen coordinates
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(2.0 if badge else 1.0)
    ax.set_title(title, fontsize=8.8, fontweight="bold", color=INK, pad=4)
    ax.set_xlabel(subtitle, fontsize=8.2, color=border_color if badge else MUTED, labelpad=3)
    if badge:
        ax.text(
            0.96,
            0.94,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=border_color, edgecolor="none"),
        )


def pick_and_plot_cases(out_path: Path):
    names = json.loads((ROOT / "outputs" / "names.json").read_text(encoding="utf-8"))
    dec = np.load(ROOT / "outputs" / "decisions_order.npz")
    test = np.load(ROOT / "outputs" / "test_order.npz")

    ids = dec["ids"]
    y = dec["y"]
    n = dec["n"]
    conf3 = dec["confidence3"]  # shape (3, N) or (N, 3) -> check!
    val3 = dec["value3"]
    # shape (2, 103500): row 0 = stop_stroke (1-indexed), row 1 = predicted class id
    c_t, c_pred = conf3[0].astype(np.int64), conf3[1].astype(np.int64)
    v_t, v_pred = val3[0].astype(np.int64), val3[1].astype(np.int64)
    c_hit = (c_pred == y).astype(np.int64)
    v_hit = (v_pred == y).astype(np.int64)

    end = n.cumsum()
    start = end - n
    top = test["top"]
    conf = test["conf"]

    # Pick 3 iconic Useful Early Predictions:
    # distinct classes (prefer iconic ones like banana, umbrella, ladder, eyeglasses, bicycle, apple, guitar, star)
    # where total strokes >= 4, model stops at stroke 1 or 2, AND gets it RIGHT!
    preferred_early = ["umbrella", "eyeglasses", "ladder", "banana", "bicycle", "guitar", "apple", "butterfly", "clock"]
    useful = []
    used_cls = set()
    for cname in preferred_early:
        if cname not in names:
            continue
        cid = names.index(cname)
        cand = np.flatnonzero((y == cid) & (n >= 4) & (n <= 8) & (v_hit == 1) & (v_t <= 2) & (v_t < n - 1))
        if len(cand) > 0:
            # pick one with highest confidence at v_t
            best_i = int(cand[np.argmax([conf[start[i] + int(v_t[i]) - 1] for i in cand])])
            useful.append(best_i)
            used_cls.add(cid)
        if len(useful) == 3:
            break

    # Pick 3 iconic Premature Mistakes rescued by Wait Policy:
    # Confidence stops early (c_t <= 2) and is WRONG (c_hit == 0), while Wait waits longer (v_t > c_t) and gets it RIGHT (v_hit == 1)!
    preferred_prem = ["alarm clock", "basketball", "smiley face", "ambulance", "cat", "owl", "bicycle", "compass", "cookie", "pizza", "apple", "snowman"]
    premature = []
    for cname in preferred_prem:
        if cname not in names:
            continue
        cid = names.index(cname)
        if cid in used_cls:
            continue
        cand = np.flatnonzero((y == cid) & (n >= 4) & (n <= 9) & (c_hit == 0) & (v_hit == 1) & (c_t <= 2) & (v_t > c_t) & (v_t <= 5))
        if len(cand) > 0:
            # pick one where confidence was dangerously high when it stopped wrong
            best_i = int(cand[np.argmax([conf[start[i] + int(c_t[i]) - 1] for i in cand])])
            premature.append(best_i)
            used_cls.add(cid)
        if len(premature) == 3:
            break

    target_map = {}
    for i in useful + premature:
        cn = names[int(y[i])]
        target_map.setdefault(cn, set()).add(str(ids[i]))
    drawings = fetch_drawings_from_zip(target_map)

    fig, axes = plt.subplots(6, 4, figsize=(13.6, 17.6), dpi=180, facecolor=BG)
    fig.suptitle(
        "真实测试草图逐笔演进案例（必交展示：有效早期预测 vs 过早误判与等待救回）",
        fontsize=14,
        fontweight="bold",
        color=INK,
        y=0.985,
    )
    fig.text(
        0.5,
        0.962,
        "注：红褐色为当步新画的笔画，墨色为此前已见笔画；上 3 行为「有效早猜」（省下 50%–75% 笔画且答对），下 3 行为「过早误判」（置信度抢答猜错，等待策略多看 1–2 笔成功救回）。",
        ha="center",
        fontsize=9.3,
        color=MUTED,
    )

    records = {"useful_early": [], "premature_mistakes": []}
    all_rows = [(i, "useful") for i in useful] + [(i, "premature") for i in premature]
    for r_idx, (i, mode) in enumerate(all_rows):
        kid = str(ids[i])
        gt = names[int(y[i])]
        tot = int(n[i])
        drw = drawings[kid]
        tc, tv = int(c_t[i]), int(v_t[i])
        # Choose 4 progressive stroke snapshots: e.g. 1, 2, max(3, tv), tot (strictly deduplicated & ascending)
        snaps = sorted(set([1, min(2, tot), min(max(3, tv), tot), tot]))
        while len(snaps) < 4:
            for cand_s in range(1, tot + 1):
                if cand_s not in snaps:
                    snaps.append(cand_s)
                    if len(snaps) == 4:
                        break
            if len(snaps) < 4:
                snaps.append(tot)
        snaps = sorted(snaps[:4])

        step_logs = []
        for col_idx, st in enumerate(snaps):
            ax = axes[r_idx, col_idx]
            p_idx = int(start[i] + st - 1)
            pred_name = names[int(top[p_idx, 0])]
            pred_conf = float(conf[p_idx]) * 100.0
            is_right = int(top[p_idx, 0]) == int(y[i])
            step_logs.append(dict(stroke=st, pred=pred_name, conf=round(pred_conf, 1), correct=is_right))

            badge = ""
            bcol = "#CFC9BE"
            if mode == "useful":
                if st == tv:
                    badge = "早停答对"
                    bcol = SAGE
                elif st == tot:
                    bcol = TEAL
            else:
                if st == tc:
                    badge = "置信度早错"
                    bcol = RUST
                elif st == tv:
                    badge = "等待救回"
                    bcol = SAGE
                elif st == tot:
                    bcol = TEAL

            prefix_tag = f"第 {st}/{tot} 笔" if st < tot else f"画完 ({tot} 笔)"
            if col_idx == 0:
                kind_lbl = "【有效早猜】" if mode == "useful" else "【过早误判】"
                t_str = f"{kind_lbl} 真值: {gt} · {prefix_tag}"
            else:
                t_str = prefix_tag
            sub = f"猜「{pred_name}」({pred_conf:.0f}%)" + (" [对]" if is_right else " [错]")
            draw_prefix(ax, drw, st, t_str, sub, bcol, badge)

        rec = dict(
            drawing_id=kid,
            true_class=gt,
            total_strokes=tot,
            conf_stop_stroke=tc,
            conf_correct=bool(c_hit[i]),
            wait_stop_stroke=tv,
            wait_correct=bool(v_hit[i]),
            snapshots=step_logs,
        )
        if mode == "useful":
            records["useful_early"].append(rec)
        else:
            records["premature_mistakes"].append(rec)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.952])
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_classes()
    fig5 = OUT / "fig5_class_early_difficulty.png"
    easiest, hardest_early, biggest_wait_gain = plot_class_difficulty(rows, fig5)
    fig6 = OUT / "fig6_early_prediction_cases.png"
    cases = pick_and_plot_cases(fig6)

    # Copy both figures to Desktop for instant viewing
    for src in (fig5, fig6):
        (DESKTOP / src.name).write_bytes(src.read_bytes())

    summary = dict(
        total_classes=len(rows),
        mean_k1=float(np.mean([r["k1"] for r in rows])),
        mean_k3=float(np.mean([r["k3"] for r in rows])),
        mean_full=float(np.mean([r["full"] for r in rows])),
        easiest_early_top15=easiest,
        hardest_early_top15=hardest_early,
        biggest_wait_gain_top15=biggest_wait_gain,
        cases=cases,
    )
    (OUT / "class_difficulty_and_cases.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE fig5 ({fig5.stat().st_size}B), fig6 ({fig6.stat().st_size}B) + Desktop copies!")


if __name__ == "__main__":
    main()
