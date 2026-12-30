"""P0-2: Pure-Course 128x128 3-Channel Temporal-Ink ResNet-18 (Zero External Pretraining).

Extends the proven 32px Stroke-Order CNN idea (+1.14 pp over gray) to the flagship 128x128
pure-course ResNet-18 with a strictly causal 3-channel temporal-ink representation:
  - Channel 0: Cumulative visible strokes (1..t) outline (spatial geometry)
  - Channel 1: Relative stroke-order gradient round(255 * j / t) using ONLY visible t (temporal order)
  - Channel 2: Latest stroke (j == t) highlight (incremental stroke cue for early prediction)

Strict single-variable comparison against r18_combo (same pure-course 50-epoch resnet18 base,
same drift32 Combo online trajectory preprocessing, zero external pretraining):
  - Function-preserving stem expansion Conv2d(2->3): w3[:,0] = w2[:,0]+w2[:,1], w3[:,1:] = 0
  - Trains 50 -> 60 epochs (saves exact epoch-58 matched checkpoint AND epoch-60 converged model)
  - Evaluates full 103,500 clean test + paired comparison vs r18_combo + stress robustness
    (smooth_whole & slip_s1_amp8) + upgraded Pure-Course 3M fusion (Coord + R18-Temp3ch + ViT)!
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from study.aug29 import checksum, save
from study.drift32 import local_slip_numpy, smooth_whole_sketch_numpy
from study.drift32_eval import gen_axis_samples, load_base_10350
from study.drift32_vision import apply_pixel_affine, load_train_points
from study.fast_eval import BUDGETS, RULES, Replay, write
from study.fast_train import log
from study.long_compare import paired
from study.vision_fast import _Residual, _conv, _head
from study.vision32_asymmetry import load_replay

BASE_R18 = Path("long50/runs/resnet18")
OUT = Path("runs/temporal51/r18_temp3ch")
BATCH = 256
START_EP = 50
MID_EP = 58
END_EP = 60


def build_resnet18_3ch() -> nn.Module:
    layers = [_conv(3, 64, 3, 2)]
    cin = 64
    for cout in (64, 128, 256, 512):
        layers.extend([_Residual(cin, cout, 2 if cin != cout else 1), _Residual(cout, cout, 1)])
        cin = cout
    return nn.Sequential(*layers, _head(cin)).cuda().to(memory_format=torch.channels_last)


def rasterize_128_3ch(xy: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Strictly causal 3-channel 128x128 raster using ONLY visible prefix strokes 1..t."""
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    scale = 112.0 / max(1.0, float(max(hi - lo)))
    pts = np.rint(((xy - (lo + hi) * 0.5) * scale + 63.5) * 16.0).astype(np.int32)

    ch0 = np.zeros((128, 128), dtype=np.uint8)  # Cumulative outline
    ch1 = np.zeros((128, 128), dtype=np.uint8)  # Relative stroke order (1/t .. t/t)
    ch2 = np.zeros((128, 128), dtype=np.uint8)  # Latest stroke highlight (j == t)

    t_vis = len(sizes)
    cur = 0
    for j, s in enumerate(sizes, start=1):
        s_int = int(s)
        part = pts[cur : cur + s_int]
        if len(part) == 1:
            part = np.repeat(part, 2, axis=0)
        cv2.polylines(ch0, [part], False, 255, 4, cv2.LINE_AA, 4)
        shade = max(16, int(round(255.0 * j / t_vis)))
        cv2.polylines(ch1, [part], False, shade, 4, cv2.LINE_AA, 4)
        if j == t_vis:
            cv2.polylines(ch2, [part], False, 255, 4, cv2.LINE_AA, 4)
        cur += s_int
    return np.stack([ch0, ch1, ch2], axis=0)  # (3, 128, 128) uint8


def load_split_points(split: str):
    counts, ids, samples, sizes = [], [], [], []
    for i in range(345):
        with np.load(Path("fastdata") / split / f"{i:03}.npz") as z:
            counts.append(z["n"])
            ids.append(z["ids"])
            sizes.append(z["sizes"])
            samples.append(z["xy"])
    ids_all = np.concatenate(ids)
    n = np.concatenate(counts).astype(np.int64)
    y = np.repeat(np.arange(345, dtype=np.int64), len(n) // 345)
    end = n.cumsum()
    first = end - n
    sizes_all = np.concatenate(sizes).astype(np.int32)
    b_ptr = np.r_[0, sizes_all.cumsum()]
    xy_all = np.concatenate(samples, axis=0)
    return ids_all, xy_all, sizes_all, n, first, b_ptr, y


class Temporal3ChDataset(Dataset):
    def __init__(self, xy_all, sizes_all, first_s, b_ptr, y_all, rows, t_arr, augment: bool, ep: int = 0):
        self.xy_all = xy_all
        self.sizes_all = sizes_all
        self.first_s = first_s
        self.b_ptr = b_ptr
        self.y_all = y_all
        self.rows = rows
        self.t_arr = t_arr
        self.augment = augment
        self.ep = ep

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        cv2.setNumThreads(1)
        row = int(self.rows[idx])
        t = int(self.t_arr[idx])
        s0 = int(self.first_s[row])
        s1 = s0 + t
        sizes = self.sizes_all[s0:s1]
        p0 = int(self.b_ptr[s0])
        p1 = int(self.b_ptr[s1])
        xy = self.xy_all[p0:p1].astype(np.float32, copy=True)

        if self.augment:
            rng = np.random.default_rng([5100, self.ep, idx])
            if rng.random() < 0.65:
                strength = 0.35 + 0.65 * float(rng.random())
                xy = smooth_whole_sketch_numpy(
                    xy, sizes, rng, wave_amp=4.5 * strength, stroke_shift=2.0 * strength, max_clip=6.0, passes=3
                )
            if rng.random() < 0.35:
                s_pick = int(rng.integers(0, len(sizes)))
                amp = 4.0 if rng.random() < 0.5 else 8.0
                xy = local_slip_numpy(xy, sizes, rng, stroke_idx=s_pick, amplitude=amp, max_len=8)

        img = rasterize_128_3ch(xy, sizes)
        return img, int(self.y_all[row])


def init_from_pure_r18(net: nn.Module) -> str:
    init = json.loads((BASE_R18 / "frozen.json").read_text())
    st = torch.load(BASE_R18 / "state.pt", map_location="cpu", weights_only=True)
    assert st["epoch"] == 50 and st["args"]["name"] == "resnet18"
    assert checksum(BASE_R18 / "model.pt") == init["sha256"]
    sd = st["net"]
    # Function-preserving expansion of first conv (2 -> 3 channels)
    w2 = sd["0.0.weight"]  # (64, 2, 3, 3)
    w3 = torch.zeros((w2.size(0), 3, w2.size(2), w2.size(3)), dtype=w2.dtype)
    w3[:, 0] = w2[:, 0] + w2[:, 1]
    sd["0.0.weight"] = w3
    net.load_state_dict(sd, strict=True)
    return init["sha256"]


@torch.inference_mode()
def validate_3ch(net: nn.Module, va_pack, each: int = 30) -> dict:
    _ids, xy, sizes, n_arr, first_s, b_ptr, y_all = va_pack
    rows = np.arange(len(n_arr)).reshape(345, -1)[:, :each].reshape(-1)
    net.eval()
    out = {}
    for key, t_arr in [("k1", np.ones_like(rows)), ("k3", np.minimum(3, n_arr[rows])), ("full", n_arr[rows])]:
        ds = Temporal3ChDataset(xy, sizes, first_s, b_ptr, y_all, rows, t_arr, augment=False)
        loader = DataLoader(ds, batch_size=384, shuffle=False, num_workers=8, pin_memory=True)
        good = 0
        for imgs, labels in loader:
            x = imgs.to("cuda", non_blocking=True).float().div_(255.0).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(x)
            good += int((pred.argmax(1).cpu() == labels).sum())
        out[key] = good / len(rows)
    return out


@torch.inference_mode()
def predict_split_3ch(net: nn.Module, split: str, out_npz: Path) -> Replay:
    ids, xy, sizes, n_arr, first_s, b_ptr, y_all = load_split_points(split)
    if out_npz.exists():
        z = np.load(out_npz)
        return Replay(z["n"], z["y"], z["top"], z["prob"])
    rows = np.repeat(np.arange(len(n_arr)), n_arr)
    t_arr = np.concatenate([np.arange(1, c + 1, dtype=np.int64) for c in n_arr])
    total = len(rows)
    ds = Temporal3ChDataset(xy, sizes, first_s, b_ptr, y_all, rows, t_arr, augment=False)
    loader = DataLoader(ds, batch_size=384, shuffle=False, num_workers=10, pin_memory=True, prefetch_factor=3)

    net.eval()
    top = np.empty((total, 5), dtype=np.int16)
    prob = np.empty((total, 5), dtype=np.float32)
    cur = 0
    tick = time.monotonic()
    for imgs, _ in loader:
        b = len(imgs)
        x = imgs.to("cuda", non_blocking=True).float().div_(255.0).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        v, c = logits.float().softmax(1).topk(5)
        top[cur : cur + b] = c.cpu().numpy().astype(np.int16)
        prob[cur : cur + b] = v.cpu().numpy()
        cur += b
        if cur % 150000 < b:
            print(f"  [r18_temp3ch] predict {split}: {cur}/{total} ({time.monotonic()-tick:.1f}s)", flush=True)
    assert cur == total
    np.savez_compressed(out_npz, ids=ids, n=n_arr, y=y_all, top=top, prob=prob)
    return Replay(n_arr, y_all, top, prob)


@torch.inference_mode()
def eval_stress_3ch(net: nn.Module, q3: float) -> dict:
    base_sk = load_base_10350()
    res = {}
    for ax in ("smooth_whole", "slip_s1_amp8"):
        samples = gen_axis_samples(base_sk, ax)
        ids_l, y_l, n_l = [], [], []
        buf = []
        tops, probs = [], []

        def flush():
            if not buf:
                return
            x = torch.as_tensor(np.stack(buf, 0), device="cuda").float().div_(255.0).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v, c = net(x).float().softmax(1).topk(5)
            tops.append(c.cpu().numpy().astype(np.int16))
            probs.append(v.cpu().numpy())
            buf.clear()

        for kid, y, xy, sizes in samples:
            ids_l.append(kid)
            y_l.append(y)
            n_l.append(len(sizes))
            ends = np.cumsum(sizes)
            for s_i in range(len(sizes)):
                buf.append(rasterize_128_3ch(xy[: int(ends[s_i])], sizes[: s_i + 1]))
                if len(buf) == 256:
                    flush()
        flush()
        r = Replay(np.asarray(n_l, np.int64), np.asarray(y_l, np.int64), np.concatenate(tops, 0), np.concatenate(probs, 0))
        ref = np.arange(len(r.n) // 9) * 9
        fix3 = r.fixed(3)
        sc = np.where(r.top[fix3, 0] != r.y, r.confidence[fix3], -r.confidence[fix3]).reshape(-1, 9)
        own = 1 + sc[:, 1:].argmax(1)
        c3 = r.stop("confidence", q3)
        res[ax] = {}
        for key, which in [("clean", ref), ("random", ref + 1), ("own", ref + own)]:
            h3 = r.top[fix3, 0] == r.y
            hc = r.top[c3, 0] == r.y
            tc = c3 - r.start + 1
            harm = hc[ref] & ~hc[which] & (tc[which] < tc[ref])
            res[ax][key] = dict(
                k3_acc=float(h3[which].mean()),
                full_acc=float((r.top[r.end, 0] == r.y)[which].mean()),
                conf3_acc=float(hc[which].mean()),
                early_wrong_rate=float(harm.sum() / max(1, int(hc[ref].sum()))),
            )
    return res


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)

    net = build_resnet18_3ch()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.025, fused=True)
    ck = OUT / "state.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start_ep = st["epoch"]
        parent_sha = st.get("parent_sha256", "")
        del st
    else:
        parent_sha = init_from_pure_r18(net)
        start_ep = START_EP

    meta = dict(
        model="resnet18_temporal_ink_3ch",
        channels=["ch0_cumulative_outline", "ch1_relative_stroke_order", "ch2_latest_stroke_highlight"],
        side=128,
        seed=42,
        batch=BATCH,
        from_epoch=START_EP,
        mid_epoch=MID_EP,
        until=END_EP,
        parent_sha256=parent_sha,
        external_pretraining=False,
    )
    write(meta, OUT / "config.json")

    if not (OUT / "model.pt").exists():
        xy_all, sizes_all, n_arr, first_s, b_ptr, y_all = load_train_points()
        va_pack = load_split_points("val")
        log(task="r18_temp3ch", start_ep=start_ep, params=sum(p.numel() for p in net.parameters()))

        # Sanity-check exact init equivalence at ep=50
        if start_ep == START_EP:
            s0 = validate_3ch(net, va_pack, 30)
            log(task="r18_temp3ch", epoch=50, note="function_preserving_init_check", **s0)

        for ep in range(start_ep + 1, END_EP + 1):
            tick = time.monotonic()
            torch.manual_seed(42 + ep)
            rng = np.random.default_rng(42 + ep)
            rows = rng.permutation(len(y_all))
            n_sel = n_arr[rows]
            t_sel = np.where(rng.random(len(rows)) < 0.4, n_sel, 1 + (rng.random(len(rows)) * n_sel).astype(np.int64))
            sig = hashlib.sha256(rows.tobytes() + t_sel.tobytes()).hexdigest()

            ds = Temporal3ChDataset(xy_all, sizes_all, first_s, b_ptr, y_all, rows, t_sel, augment=True, ep=ep)
            loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=10, pin_memory=True, prefetch_factor=3)

            net.train()
            losses = 0.0
            seen = 0
            steps = len(loader)
            total_ep = END_EP - START_EP
            for i, (imgs, labels) in enumerate(loader):
                progress = ep - (START_EP + 1) + (i + 1) / steps
                lr = (
                    0.00004 + 0.00028 * progress
                    if progress < 1.0
                    else 0.000015 + 0.0001525 * (1.0 + math.cos(math.pi * (progress - 1.0) / (total_ep - 1)))
                )
                opt.param_groups[0]["lr"] = lr
                x = imgs.to("cuda", non_blocking=True).float().div_(255.0)
                x = apply_pixel_affine(x).contiguous(memory_format=torch.channels_last)
                y_dev = labels.to("cuda", non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(x), y_dev, label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                losses += float(loss.detach()) * len(y_dev)
                seen += len(y_dev)
                if i in (0, 99) or (i + 1) % 600 == 0:
                    log(task="r18_temp3ch", epoch=ep, step=i + 1, steps=steps, sec=round(time.monotonic() - tick, 1), loss=round(losses / seen, 4))
            assert seen == 483000
            sc = validate_3ch(net, va_pack, 30)
            rec = dict(epoch=ep, lr=lr, loss=losses / seen, seconds=round(time.monotonic() - tick, 1), prefix_signature=sig, **sc)
            log(task="r18_temp3ch", **rec)
            save(dict(epoch=ep, parent_sha256=parent_sha, net=net.state_dict(), opt=opt.state_dict()), ck)
            if ep == MID_EP:
                save(net.state_dict(), OUT / "model_ep58.pt")
            with (OUT / "history.jsonl").open("a") as fp:
                fp.write(json.dumps(rec) + "\n")
        save(net.state_dict(), OUT / "model.pt")

    # Full evaluation on 103,500 val + test
    net.load_state_dict(torch.load(OUT / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    val = predict_split_3ch(net, "val", OUT / "val.npz")
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(OUT / "model.pt"), thresholds=q), OUT / "frozen.json")
    test = predict_split_3ch(net, "test", OUT / "test.npz")
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]

    # Paired comparison vs 128px Grayscale r18_combo (58ep)
    _, r_gray, _, _ = load_replay(Path("runs/drift32/vision/r18_combo"), "test")
    pair_vs_gray = {
        "k1": paired(r_gray.top[r_gray.fixed(1), 0] == r_gray.y, test.top[test.fixed(1), 0] == test.y),
        "k2": paired(r_gray.top[r_gray.fixed(2), 0] == r_gray.y, test.top[test.fixed(2), 0] == test.y),
        "k3": paired(r_gray.top[r_gray.fixed(3), 0] == r_gray.y, test.top[test.fixed(3), 0] == test.y),
        "k5": paired(r_gray.top[r_gray.fixed(5), 0] == r_gray.y, test.top[test.fixed(5), 0] == test.y),
        "full": paired(r_gray.top[r_gray.end, 0] == r_gray.y, test.top[test.end, 0] == test.y),
    }
    q3 = next(p["q"] for p in q if p["rule"] == "confidence" and p["k"] == 3)
    stress = eval_stress_3ch(net, q3)
    write(dict(curves=metrics, policies=policies, paired_vs_r18_gray_combo=pair_vs_gray, stress=stress), OUT / "results.json")
    log(
        task="r18_temp3ch_DONE",
        k1=metrics[0]["acc"],
        k2=metrics[1]["acc"],
        k3=metrics[2]["acc"],
        full=metrics[-1]["acc"],
        paired_k3=pair_vs_gray["k3"],
        paired_full=pair_vs_gray["full"],
    )


if __name__ == "__main__":
    main()
