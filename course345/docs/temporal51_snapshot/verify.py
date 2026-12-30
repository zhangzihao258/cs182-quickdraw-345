"""Reconcile published aggregate counts. No network, datasets or ML dependencies."""
import csv
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(filename):
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(value, expected, label):
    check(isclose(float(value), float(expected), abs_tol=1e-6), label)


def verify():
    aug = {(r["model"], r["arm"]): float(r["acc"]) for r in rows("aug_summary.csv")}
    for arm in ("G", "A", "B", "AB"):
        close(aug["mean", arm], (aug["order", arm] + aug["coord", arm]) / 2, arm)
    close(aug["mean", "A"] - aug["mean", "G"], 0.241545894, "G+A vs G")
    matched = rows("aug_matched.csv")
    close(sum(float(r["delta"]) for r in matched if r["seed"] != "mean") / 3,
          next(r["delta"] for r in matched if r["seed"] == "mean"), "matched coverage")

    roster = {r["id"]: r for r in rows("roster.csv")}
    for r in rows("vs_tiny.csv"):
        lhs, rhs = (roster[r[k]] for k in ("lhs", "rhs"))
        close(float(lhs["tune_top1_pct_5511"]) - float(rhs["tune_top1_pct_5511"]),
              r["delta_pp"], r["lhs"])
    scores = {r["model"]: r for r in rows("fusion_scores.csv")}
    for model, r in scores.items():
        check(int(r["n"]) == 34500, model)
        close(int(r["correct"]) / 345, r["top1_pct"], model)
    close(scores["fixed"]["top1_pct"], roster["trv442"]["tune_top1_pct_5511"], "fixed")
    for r in rows("fusion_pairs.csv"):
        change = int(scores[r["lhs"]]["correct"]) - int(scores[r["rhs"]]["correct"])
        check(change == int(r["W"]) - int(r["L"]), "fusion wins and losses")
        close(change / 345, r["delta_pp"], "fusion delta")

    stop = {(r["预算"], r["代码名称"]): r for r in rows("stop_metrics.csv")}
    pairs = json.loads((HERE / "stop_pairs.json").read_text(encoding="utf-8"))
    for budget in ("k2", "k3"):
        for name, r in pairs[budget].items():
            lhs, rhs = name.split("_vs_")
            a, b = (stop["固定前 " + budget[1] + " 笔", "Fixed" if m == "reference" else m]
                    for m in (lhs, rhs))
            parts = [r[k] for k in ("earlier", "same", "later")]
            check(sum(p["n"] for p in parts) == int(a["样本数"]) == int(b["样本数"]) == 12075, name)
            for key in ("gain", "loss"):
                check(sum(p[key] for p in parts) == r[key], name)
            change = int(a["答对张数"]) - int(b["答对张数"])
            check(change == r["gain"] - r["loss"], name)
            close(100 * change / 12075, r["delta_pp"], name)
            check(sum(p["strokes"] for p in parts) == r["extra_strokes"]
                  == int(a["总观察笔数"]) - int(b["总观察笔数"]), name)
            if name == "Meta8_vs_Mori_Linear":
                check(a["成本匹配"] == b["成本匹配"] == "通过", budget)
                print(budget, "Meta8 vs Mori:", change, "net correct,", r["extra_strokes"], "net strokes")

    bonus = rows("bonus_k3_5511.csv")
    check({r["comparison"] for r in bonus} ==
          {"R3-R2", "R3-R4", "R3-R1", "R3-R0", "SPN-conf"}, "bonus arms")
    for r in bonus:
        check(r["seed"] == "5511" and int(r["N"]) == 12075, "bonus scope")
        close(float(r["left_pct"]) - float(r["right_pct"]), r["delta_pp"], r["comparison"])
        close((int(r["wins"]) - int(r["losses"])) * 100 / int(r["N"]),
              r["delta_pp"], r["comparison"])
        close(float(r["strokes_left"]) - float(r["strokes_right"]), r["gap"], "bonus cost")
        check(r["matched"] == "True" and abs(float(r["gap"])) <= .01, "bonus matching")
    print("OK: aggregate consistency for tasks 1-4")


if __name__ == "__main__":
    verify()
