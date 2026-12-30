"""Cross-Architecture Vision Validation of 128x128 3-Channel Temporal-Ink on ViT (6-Layer, 50->60ep).

Pure-course zero external pretraining! Tests whether our strictly causal 3-channel Temporal-Ink
encoding (Ch0 cumulative outline, Ch1 relative stroke order j/t, Ch2 latest stroke highlight)
generalizes beyond CNNs (ResNet-18: +0.72 pp k3, +0.53 pp full, earlier stopping at T=1.05)
to patch-attention Vision Transformers (ViT 6-Layer 128px).

Exact function-preserving stem expansion on long50/runs/vit/state.pt:
  stem.0.0.weight: (48, 2, 3, 3) -> (48, 3, 3, 3) with w3[:, 0] = w2[:, 0] + w2[:, 1], w3[:, 1:] = 0.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from study.aug29 import checksum, save
from study.drift32_vision import apply_pixel_affine, load_train_points
from study.fast_eval import BUDGETS, RULES, Replay, write
from study.fast_train import log
from study.long_compare import paired
from study.temporal51_cnn3ch import (
    Temporal3ChDataset,
    eval_stress_3ch,
    load_split_points,
    predict_split_3ch,
    validate_3ch,
)
from study.vision_fast import _AttentionBlock, _conv
from study.vision32_asymmetry import load_replay

BASE_VIT = Path("long50/runs/vit")
OUT = Path("runs/temporal51/vit_temp3ch")
BATCH = 256
START_EP = 50
MID_EP = 58
END_EP = 60


class RasterViT3Ch(nn.Module):
    def __init__(self, side: int = 128, stride: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            _conv(3, 48, stride=stride),
            _conv(48, 96, stride=2),
            _conv(96, 192, stride=2, act=False),
        )
        self.pos = nn.Parameter(torch.randn(1, (side // (stride * 4)) ** 2, 192) * 0.02)
        self.blocks = nn.Sequential(*(_AttentionBlock() for _ in range(6)))
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 345))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(x).flatten(2).transpose(1, 2)
        z = self.blocks(tokens + self.pos.to(tokens.dtype))
        return self.head(z.mean(dim=1))


def init_from_pure_vit(net: nn.Module) -> str:
    init = json.loads((BASE_VIT / "frozen.json").read_text())
    st = torch.load(BASE_VIT / "state.pt", map_location="cpu", weights_only=True)
    assert st["epoch"] == 50 and st["args"]["name"] == "vit"
    assert checksum(BASE_VIT / "model.pt") == init["sha256"]
    sd = st["net"]
    w2 = sd["stem.0.0.weight"]  # (48, 2, 3, 3)
    w3 = torch.zeros((w2.size(0), 3, w2.size(2), w2.size(3)), dtype=w2.dtype)
    w3[:, 0] = w2[:, 0] + w2[:, 1]
    sd["stem.0.0.weight"] = w3
    net.load_state_dict(sd, strict=True)
    return init["sha256"]


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)

    net = RasterViT3Ch(128, 2).cuda().to(memory_format=torch.channels_last)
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
        parent_sha = init_from_pure_vit(net)
        start_ep = START_EP

    meta = dict(
        model="vit_temporal_ink_3ch",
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
        log(task="vit_temp3ch", start_ep=start_ep, params=sum(p.numel() for p in net.parameters()))

        if start_ep == START_EP:
            s0 = validate_3ch(net, va_pack, 30)
            log(task="vit_temp3ch", epoch=50, note="function_preserving_init_check", **s0)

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
            assert seen == 483000
            sc = validate_3ch(net, va_pack, 30)
            rec = dict(epoch=ep, lr=lr, loss=losses / seen, seconds=round(time.monotonic() - tick, 1), prefix_signature=sig, **sc)
            log(task="vit_temp3ch", **rec)
            save(dict(epoch=ep, parent_sha256=parent_sha, net=net.state_dict(), opt=opt.state_dict()), ck)
            if ep == MID_EP:
                save(net.state_dict(), OUT / "model_ep58.pt")
            with (OUT / "history.jsonl").open("a") as fp:
                fp.write(json.dumps(rec) + "\n")
        save(net.state_dict(), OUT / "model.pt")

    net.load_state_dict(torch.load(OUT / "model.pt", map_location="cpu", weights_only=True))
    net.eval()
    val = predict_split_3ch(net, "val", OUT / "val.npz")
    q = [dict(rule=r, k=k, q=val.fit(r, k)) for r in RULES for k in BUDGETS]
    write(dict(sha256=checksum(OUT / "model.pt"), thresholds=q), OUT / "frozen.json")
    test = predict_split_3ch(net, "test", OUT / "test.npz")
    metrics = [dict(k=k, **test.measure(test.fixed(k))) for k in [*range(1, 16), "full"]]
    policies = [dict(**p, **test.measure(test.stop(p["rule"], p["q"]))) for p in q]

    _, r_gray, _, _ = load_replay(Path("runs/drift32/vit/vit_combo"), "test")
    pair_vs_gray = {
        "k1": paired(r_gray.top[r_gray.fixed(1), 0] == r_gray.y, test.top[test.fixed(1), 0] == test.y),
        "k2": paired(r_gray.top[r_gray.fixed(2), 0] == r_gray.y, test.top[test.fixed(2), 0] == test.y),
        "k3": paired(r_gray.top[r_gray.fixed(3), 0] == r_gray.y, test.top[test.fixed(3), 0] == test.y),
        "k5": paired(r_gray.top[r_gray.fixed(5), 0] == r_gray.y, test.top[test.fixed(5), 0] == test.y),
        "full": paired(r_gray.top[r_gray.end, 0] == r_gray.y, test.top[test.end, 0] == test.y),
    }
    q3 = next(p["q"] for p in q if p["rule"] == "confidence" and p["k"] == 3)
    stress = eval_stress_3ch(net, q3)
    write(dict(curves=metrics, policies=policies, paired_vs_vit_gray_combo=pair_vs_gray, stress=stress), OUT / "results.json")
    log(
        task="vit_temp3ch_DONE",
        k1=metrics[0]["acc"],
        k2=metrics[1]["acc"],
        k3=metrics[2]["acc"],
        full=metrics[-1]["acc"],
        paired_k3=pair_vs_gray["k3"],
        paired_full=pair_vs_gray["full"],
    )


if __name__ == "__main__":
    main()
