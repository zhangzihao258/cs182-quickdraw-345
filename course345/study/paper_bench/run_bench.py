"""Unified full-sketch data-efficiency benchmark runner (strictly full-sketch, zero early-stopping)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from data import FullSketchData, NUM_CLASSES, render_image_batch
from models import build_model

OUT_ROOT = Path("runs/paper_bench/results")

# Independently tuned fair hyperparameters per architecture family (no handicapped baselines)
MODEL_SPECS: dict[str, dict] = {
    "sketchxai_tiny": dict(
        kind="stroke", pretrained="hf://WinKawaks/vit-tiny-patch16-224",
        batch=384, trunk_lr=3e-4, new_lr=1e-3, wd=0.02, ls=0.05, clip=2.0,
        epochs={100: 32, 350: 22, 700: 18, 1400: 15}, warmup=2,
    ),
    "sketchxai_base": dict(
        kind="stroke", pretrained="hf://google/vit-base-patch16-224",
        batch=256, trunk_lr=1.5e-4, new_lr=8e-4, wd=0.03, ls=0.05, clip=2.0,
        epochs={100: 26, 350: 18, 700: 14, 1400: 12}, warmup=2,
    ),
    "sketch_r2cnn": dict(
        kind="r2cnn", pretrained="torchvision://ResNet50_IMAGENET1K_V2 (layer1..4; 8-ch conv1+BiLSTM scratch)",
        batch=224, trunk_lr=4e-4, new_lr=1.2e-3, wd=0.02, ls=0.05, clip=3.0,
        epochs={100: 28, 350: 20, 700: 16, 1400: 14}, warmup=1,
    ),
    "sketchanet": dict(
        kind="image", render="gray3", aug="standard", pretrained="scratch (official)",
        batch=384, trunk_lr=1.5e-3, new_lr=1.5e-3, wd=0.02, ls=0.05, clip=3.0,
        epochs={100: 36, 350: 26, 700: 22, 1400: 18}, warmup=1,
    ),
    "vanilla_r50": dict(
        kind="image", render="gray3", aug="standard", pretrained="torchvision://ResNet50_IMAGENET1K_V2",
        batch=256, trunk_lr=4e-4, new_lr=2e-3, wd=0.02, ls=0.05, clip=3.0,
        epochs={100: 28, 350: 20, 700: 16, 1400: 14}, warmup=1,
    ),
    "ours_r50": dict(
        kind="image", render="ours_3ch", aug="ours_drift32", pretrained="torchvision://ResNet50_IMAGENET1K_V2",
        batch=256, trunk_lr=4e-4, new_lr=2e-3, wd=0.02, ls=0.05, clip=3.0,
        epochs={100: 28, 350: 20, 700: 16, 1400: 14}, warmup=1,
    ),
    "ours_convnext": dict(
        kind="image", render="ours_3ch", aug="ours_drift32", pretrained="torchvision://ConvNeXt_Tiny_IMAGENET1K_V1",
        batch=256, trunk_lr=2.5e-4, new_lr=1.5e-3, wd=0.05, ls=0.05, clip=3.0,
        epochs={100: 28, 350: 20, 700: 16, 1400: 14}, warmup=1,
    ),
    "ours_coord": dict(
        kind="coord", aug="ours_drift32", pretrained="scratch (0.80M)",
        batch=384, trunk_lr=1.5e-3, new_lr=1.5e-3, wd=0.025, ls=0.03, clip=2.0,
        epochs={100: 40, 350: 30, 700: 24, 1400: 24}, warmup=2,
    ),
}


def forward_batch(model, spec: dict, data: FullSketchData, rows: np.ndarray,
                  training: bool, rng_gpu: torch.Generator | None):
    kind = spec["kind"]
    if kind == "stroke":
        inp, y = data.make_stroke_batch(rows, aug=training, rng_gpu=rng_gpu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(*inp)
        return logits, y
    if kind == "r2cnn":
        aug = "standard" if training else "none"
        x, length, y = data.make_point_batch(rows, aug_mode=aug, rng_gpu=rng_gpu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, length, rng_gpu if training else None)
        return logits, y
    if kind == "image":
        aug = spec["aug"] if training else "none"
        x, length, y = data.make_point_batch(rows, aug_mode=aug, rng_gpu=rng_gpu)
        img = render_image_batch(x, length, mode=spec["render"], side=128, training=training, rng_gpu=rng_gpu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img)
        return logits, y
    if kind == "coord":
        aug = spec["aug"] if training else "none"
        x, length, y = data.make_point_batch(rows, aug_mode=aug, rng_gpu=rng_gpu)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, length)
        return logits, y
    raise ValueError(kind)


@torch.inference_mode()
def evaluate_split(model, spec: dict, data: FullSketchData, rows: np.ndarray, save_topk: bool = False) -> dict:
    model.eval()
    bs = max(spec["batch"], 256) if spec["kind"] != "stroke" else spec["batch"]
    batches = data.stroke_batches(rows, bs) if spec["kind"] == "stroke" else data.length_batches(rows, bs)
    top1_hits = 0
    top5_hits = 0
    total = 0
    pred_top5 = np.empty((len(data.n), 5), dtype=np.int16) if save_topk else None
    prob_top5 = np.empty((len(data.n), 5), dtype=np.float16) if save_topk else None
    for br in batches:
        logits, y = forward_batch(model, spec, data, br, training=False, rng_gpu=None)
        probs = logits.float().softmax(dim=1)
        vals, idx = probs.topk(5, dim=1)
        top1_hits += int((idx[:, 0] == y).sum().item())
        top5_hits += int((idx == y[:, None]).any(dim=1).sum().item())
        total += len(br)
        if save_topk:
            pred_top5[br] = idx.cpu().numpy().astype(np.int16)
            prob_top5[br] = vals.cpu().numpy().astype(np.float16)
    out = dict(n=total, top1_correct=top1_hits, top5_correct=top5_hits,
               top1=top1_hits / total, top5=top5_hits / total)
    if save_topk:
        out["pred_top5"] = pred_top5[rows]
        out["prob_top5"] = prob_top5[rows]
    return out


def make_optimizer(model, spec: dict):
    if hasattr(model, "param_groups"):
        pg = model.param_groups(spec["trunk_lr"], spec["new_lr"])
        peaks = [g["lr"] for g in pg]
    else:
        pg = [{"params": list(model.parameters()), "lr": spec["trunk_lr"]}]
        peaks = [spec["trunk_lr"]]
    opt = torch.optim.AdamW(pg, weight_decay=spec["wd"], fused=True)
    return opt, peaks


def smoke_test(tr: FullSketchData):
    print("=== RUNNING SMOKE TEST ON ALL 8 ARCHITECTURES ===", flush=True)
    sample_rows = tr.stratified_subset(1, seed=42)[:32]
    rng_gpu = torch.Generator(device="cuda").manual_seed(123)
    for name, spec in MODEL_SPECS.items():
        t0 = time.monotonic()
        m = build_model(name).cuda()
        if spec["kind"] == "image":
            m = m.to(memory_format=torch.channels_last)
        n_params = sum(p.numel() for p in m.parameters())
        opt, _ = make_optimizer(m, spec)
        m.train()
        opt.zero_grad(set_to_none=True)
        logits, y = forward_batch(m, spec, tr, sample_rows, training=True, rng_gpu=rng_gpu)
        loss = F.cross_entropy(logits, y, label_smoothing=spec["ls"])
        loss.backward()
        grad_ok = True
        if name == "sketch_r2cnn":
            g = m.rnn.weight_ih_l0.grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0, "R2CNN RNN grad dead!"
        if name.startswith("sketchxai"):
            g = m.rnn.weight_ih_l0.grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0, "SketchXAI RNN grad dead!"
            assert m.loaded_tensors == 195
        opt.step()
        dt = time.monotonic() - t0
        print(f"  [PASS] {name:16s} | params={n_params:10,d} | loss={loss.item():.4f} | grad={grad_ok} | {dt:.2f}s", flush=True)
        del m, opt
        torch.cuda.empty_cache()
    print("=== ALL SMOKE TESTS PASSED ===", flush=True)


def run_one(name: str, n_per_class: int, tr: FullSketchData, va: FullSketchData, te: FullSketchData,
            seed: int = 42, keep_ckpt: bool = False):
    spec = MODEL_SPECS[name]
    run_dir = OUT_ROOT / name / f"n{n_per_class}"
    res_path = run_dir / "result.json"
    if res_path.exists():
        old = json.loads(res_path.read_text())
        print(f"[SKIP] {name} n={n_per_class} already done: test_top1={old['test']['top1']:.4%}", flush=True)
        return old

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_rows = tr.stratified_subset(n_per_class, seed=42)
    # Fast validation subset: 50 per class = 17,250 sketches (fixed nested prefix of val)
    val_rows = va.stratified_subset(50, seed=100)
    test_rows = np.arange(len(te.n))
    assert not np.intersect1d(tr.ids[train_rows], va.ids[val_rows]).size
    assert not np.intersect1d(tr.ids[train_rows], te.ids[test_rows]).size

    model = build_model(name).cuda()
    if spec["kind"] == "image":
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    opt, peaks = make_optimizer(model, spec)
    epochs = spec["epochs"][n_per_class]
    warmup = spec["warmup"]

    print(f"\n[START] {name} | n={n_per_class}/cls ({len(train_rows):,d} total) | epochs={epochs} | params={n_params:,d}", flush=True)
    t_start = time.monotonic()
    history = []
    best_val = -1.0
    best_epoch = -1
    best_state = None
    max_tokens = 28000 if name == "sketch_r2cnn" else 36864

    for ep in range(1, epochs + 1):
        t_ep = time.monotonic()
        model.train()
        rng_np = np.random.default_rng(seed * 1000 + ep * 37 + n_per_class)
        rng_gpu = torch.Generator(device="cuda").manual_seed(seed * 1000 + ep * 97 + n_per_class)

        if spec["kind"] == "stroke":
            batches = tr.stroke_batches(train_rows, spec["batch"], rng=rng_np,
                                        max_pts=24000 if name == "sketchxai_base" else 42000)
        else:
            batches = tr.length_batches(train_rows, spec["batch"], rng=rng_np, max_tokens=max_tokens)

        loss_sum = torch.zeros((), device="cuda")
        seen = 0
        for step_i, br in enumerate(batches):
            u = (ep - 1) + (step_i + 1) / len(batches)
            if u < warmup:
                scale = 0.1 + 0.9 * (u / warmup)
            else:
                prog = (u - warmup) / max(1e-6, epochs - warmup)
                scale = 0.02 + 0.49 * (1.0 + math.cos(math.pi * prog))
            for g, pk in zip(opt.param_groups, peaks):
                g["lr"] = pk * scale

            opt.zero_grad(set_to_none=True)
            logits, y = forward_batch(model, spec, tr, br, training=True, rng_gpu=rng_gpu)
            loss = F.cross_entropy(logits, y, label_smoothing=spec["ls"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec["clip"])
            opt.step()
            loss_sum += loss.detach() * len(br)
            seen += len(br)

        assert seen == len(train_rows), f"Seen {seen} != {len(train_rows)}"
        val_m = evaluate_split(model, spec, va, val_rows, save_topk=False)
        ep_sec = time.monotonic() - t_ep
        row = dict(epoch=ep, train_loss=round(float(loss_sum) / seen, 5),
                   val_top1=val_m["top1"], val_top5=val_m["top5"], sec=round(ep_sec, 1))
        history.append(row)
        is_best = val_m["top1"] > best_val
        if is_best:
            best_val = val_m["top1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs) or ep % 4 == 0 or is_best:
            print(f"  ep {ep:2d}/{epochs} | loss={row['train_loss']:.4f} | val_top1={row['val_top1']:.4%} "
                  f"| {ep_sec:.1f}s {'*BEST*' if is_best else ''}", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    if keep_ckpt:
        torch.save(best_state, run_dir / "best.pt")

    t_eval = time.monotonic()
    test_m = evaluate_split(model, spec, te, test_rows, save_topk=True)
    eval_sec = time.monotonic() - t_eval
    total_sec = time.monotonic() - t_start

    # Save lightweight top-5 predictions (~2.5 MB) for exact paired CI & optional dual-stream check
    np.savez_compressed(
        run_dir / "test_top5.npz",
        ids=te.ids, y=te.y.astype(np.int16),
        top=test_m.pop("pred_top5"), prob=test_m.pop("prob_top5"),
    )

    result = dict(
        model=name,
        n_per_class=n_per_class,
        train_samples=int(len(train_rows)),
        params=int(n_params),
        pretrained=spec["pretrained"],
        epochs=epochs,
        best_epoch=best_epoch,
        best_val_top1=best_val,
        test=test_m,
        total_sec=round(total_sec, 1),
        eval_sec=round(eval_sec, 1),
        history=history,
    )
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[DONE] {name} n={n_per_class} | best_ep={best_epoch}/{epochs} | val={best_val:.4%} "
          f"| TEST_TOP1={test_m['top1']:.4%} (Top5={test_m['top5']:.4%}) | {total_sec:.1f}s", flush=True)

    del model, opt, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--models", nargs="+", default=list(MODEL_SPECS.keys()))
    p.add_argument("--budgets", nargs="+", type=int, default=[100, 350, 700, 1400])
    p.add_argument("--mem-frac", type=float, default=0.28)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)

    t0 = time.monotonic()
    tr = FullSketchData("train", "cuda")
    if args.smoke:
        smoke_test(tr)
        return
    va = FullSketchData("val", "cuda")
    te = FullSketchData("test", "cuda")
    print(f"Loaded train/val/test to GPU in {time.monotonic()-t0:.1f}s", flush=True)

    for budget in args.budgets:
        for name in args.models:
            run_one(name, budget, tr, va, te, seed=args.seed, keep_ckpt=(budget == 1400))


if __name__ == "__main__":
    main()
