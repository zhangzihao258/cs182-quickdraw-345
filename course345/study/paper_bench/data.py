"""Full-sketch data loader, strictly nested stratified subsets, and vectorized GPU rasterization.

All experiments in paper_bench evaluate FULL-SKETCH 345-way classification only
(zero early-stopping interference). Every model sees identical nested training subsets
and the exact same 103,500-sketch frozen test set.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

try:
    from study.drift32 import smooth_whole_sketch_torch
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from study.drift32 import smooth_whole_sketch_torch


NUM_CLASSES = 345
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


class FullSketchData:
    """Loads official 345-class vector coordinates directly to GPU (full sketches only)."""

    def __init__(self, split: str, device: str = "cuda"):
        assert split in ("train", "val", "test")
        self.split = split
        self.device = device
        ids_list, n_list, sizes_list, xy_list = [], [], [], []
        root = Path("fastdata") / split
        for c in range(NUM_CLASSES):
            with np.load(root / f"{c:03d}.npz") as z:
                ids_list.append(z["ids"])
                n_list.append(z["n"])
                sizes_list.append(z["sizes"])
                xy_list.append(z["xy"])
        self.ids = np.concatenate(ids_list)
        self.n = np.concatenate(n_list).astype(np.int64)
        self.s = np.concatenate(sizes_list).astype(np.int64)
        xy = np.concatenate(xy_list)
        per_class = len(self.n) // NUM_CLASSES
        self.y = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), per_class)

        expected_n = 483000 if split == "train" else 103500
        assert len(self.n) == expected_n, f"Unexpected size {len(self.n)} for {split}"
        split_file = Path("data/processed/split_ids.json")
        if split_file.exists():
            expected_ids = set(map(int, json.loads(split_file.read_text())[split]))
            assert set(map(int, self.ids)) == expected_ids, f"ID mismatch on {split}"

        # Per-sketch stroke indexing
        self.stroke_end = self.n.cumsum()
        self.stroke_start = self.stroke_end - self.n

        # Per-stroke point indexing
        self.pt_end_stroke = self.s.cumsum()
        self.pt_start_stroke = self.pt_end_stroke - self.s

        # Per-sketch point indexing (full sketch)
        self.pt_start = self.pt_start_stroke[self.stroke_start]
        self.pt_len = self.pt_end_stroke[self.stroke_end - 1] - self.pt_start
        assert int(self.pt_len.sum()) == len(xy)

        # Store packed (N_pts + 1, 3): [x, y, is_stroke_end] on GPU as uint8
        packed = np.zeros((len(xy) + 1, 3), dtype=np.uint8)
        packed[:-1, :2] = xy
        packed[self.pt_end_stroke - 1, 2] = 1
        self.packed_gpu = torch.as_tensor(packed, device=device)
        self.xy_gpu = self.packed_gpu[:-1, :2]

    def stratified_subset(self, n_per_class: int, seed: int = 42) -> np.ndarray:
        """Strictly nested stratified subset: subset(100) ⊂ subset(350) ⊂ subset(700) ⊂ subset(1400)."""
        per_class = len(self.n) // NUM_CLASSES
        assert 1 <= n_per_class <= per_class
        chosen = []
        for c in range(NUM_CLASSES):
            rng = np.random.default_rng(seed + c * 9973)
            perm = rng.permutation(per_class)
            chosen.append(c * per_class + perm[:n_per_class])
        return np.concatenate(chosen)

    def length_batches(self, rows: np.ndarray, batch_size: int, rng: np.random.Generator | None = None,
                       max_tokens: int = 36864) -> list[np.ndarray]:
        """Group sketches of similar point counts to minimize padding waste."""
        lens = self.pt_len[rows]
        bins = np.searchsorted([24, 40, 64, 96, 144, 224, 384], lens)
        batches: list[np.ndarray] = []
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            if rng is not None:
                rng.shuffle(idx)
            max_l = int(lens[idx].max())
            bs = min(batch_size, max(8, max_tokens // max(1, max_l)))
            for j in range(0, len(idx), bs):
                batches.append(rows[idx[j:j + bs]])
        if rng is not None:
            rng.shuffle(batches)
        return batches

    def stroke_batches(self, rows: np.ndarray, batch_size: int, rng: np.random.Generator | None = None,
                       max_pts: int = 40000) -> list[np.ndarray]:
        """Group sketches by stroke count for SketchXAI."""
        ns = self.n[rows]
        lens = self.pt_len[rows]
        bins = np.searchsorted([3, 5, 8, 12, 20, 40, 80], ns)
        batches: list[np.ndarray] = []
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            if rng is not None:
                rng.shuffle(idx)
            cum = np.cumsum(lens[idx])
            j = 0
            while j < len(idx):
                limit = max_pts + (cum[j - 1] if j else 0)
                h = min(len(idx), j + batch_size, max(j + 1, int(np.searchsorted(cum, limit, side="right"))))
                batches.append(rows[idx[j:h]])
                j = h
        if rng is not None:
            rng.shuffle(batches)
        return batches

    def make_point_batch(
        self,
        rows: np.ndarray,
        aug_mode: str = "none",
        rng_gpu: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_pad [B, L, 3], lengths [B], labels [B]) in 0..255 coordinate space."""
        dev = self.device
        lens = self.pt_len[rows]
        max_l = int(lens.max())
        length = torch.as_tensor(lens, device=dev, dtype=torch.long)
        start = torch.as_tensor(self.pt_start[rows], device=dev, dtype=torch.long)
        step = torch.arange(max_l, device=dev)
        valid = step[None, :] < length[:, None]
        idx = torch.where(valid, start[:, None] + step[None, :], len(self.packed_gpu) - 1)
        x = self.packed_gpu[idx].float()  # (B, L, 3): x, y, end
        y = torch.as_tensor(self.y[rows], device=dev, dtype=torch.long)

        if aug_mode != "none":
            assert rng_gpu is not None
            end = (x[..., 2] > 0.5) & valid
            st = F.pad(end[:, :-1], (1, 0), value=True) & valid
            xy = x[..., :2]
            if aug_mode == "ours_drift32":
                xy = smooth_whole_sketch_torch(
                    xy, valid, st, end, rng_gpu,
                    prob=0.65, wave_amp=4.0, stroke_shift=1.8, max_clip=5.5,
                )
            # Shared standard geometric augmentation for fair comparison: rotation +/-10 deg, 25% hflip
            b = len(rows)
            ang = (torch.rand((b, 1), device=dev, generator=rng_gpu) - 0.5) * 0.35
            c, s = ang.cos(), ang.sin()
            u, v = xy[..., 0] - 128.0, xy[..., 1] - 128.0
            rx = c * u - s * v + 128.0
            ry = s * u + c * v + 128.0
            flip = (torch.rand((b, 1), device=dev, generator=rng_gpu) < 0.25).float()
            rx = torch.where(flip > 0.5, 255.0 - rx, rx)
            xy = torch.stack((rx, ry), dim=-1)
            x = torch.cat((xy, x[..., 2:3]), dim=-1)

        return x, length, y

    def make_stroke_batch(
        self,
        rows: np.ndarray,
        aug: bool = False,
        rng_gpu: torch.Generator | None = None,
    ) -> tuple:
        """Packed per-stroke batch matching official WinKawaks/SketchXAI collate semantics."""
        dev = self.device
        b = len(rows)
        t = np.minimum(self.n[rows], 196)
        owner = np.repeat(np.arange(b), t)
        rank = np.arange(len(owner)) - np.repeat(t.cumsum() - t, t)
        st = self.stroke_start[rows[owner]] + rank
        size = self.s[st]
        order = np.argsort(-size, kind="stable")
        hist = np.bincount(size)
        counts = hist[:0:-1].cumsum()[::-1].copy()
        time_idx = np.repeat(np.arange(len(counts)), counts)
        which = order[np.arange(len(time_idx)) - np.repeat(counts.cumsum() - counts, counts)]
        pos_idx = self.pt_start_stroke[st[which]] + time_idx

        def put(a):
            return torch.as_tensor(a, device=dev)

        stroke, is_first, is_last, pos = put(np.stack([which, time_idx == 0, time_idx == size[which] - 1, pos_idx]))
        who, ordinal, start_pt = put(np.stack([owner, rank, self.pt_start_stroke[st]]))
        pts = self.xy_gpu[pos].float()
        groups = who[stroke]
        index = groups[:, None].expand(-1, 2)
        lo = pts.new_full((b, 2), 256.0).scatter_reduce_(0, index, pts, reduce="amin")
        hi = pts.new_full((b, 2), -1.0).scatter_reduce_(0, index, pts, reduce="amax")
        scale = (hi - lo).amax(1, keepdim=True).clamp_min(1.0)
        start_xy = (2.0 * self.xy_gpu[start_pt].float() - lo[who] - hi[who]) / scale[who]
        prev = self.xy_gpu[(pos - 1).clamp_min(0)].float()
        delta = (pts - prev) * (1.0 - is_first[:, None].float()) * 2.0 / scale[groups]

        if aug:
            assert rng_gpu is not None
            ang = (torch.rand(b, device=dev, generator=rng_gpu) - 0.5) * 0.35
            c, s = ang.cos(), ang.sin()
            rot = torch.stack([c, s, -s, c], 1).view(b, 2, 2)
            flip = torch.where(torch.rand(b, device=dev, generator=rng_gpu) < 0.25, -1.0, 1.0)
            start_xy = (start_xy[:, :, None] * rot[who]).sum(1)
            delta = (delta[:, :, None] * rot[groups]).sum(1)
            start_xy = torch.stack([start_xy[:, 0] * flip[who], start_xy[:, 1]], 1)
            delta = torch.stack([delta[:, 0] * flip[groups], delta[:, 1]], 1)

        packed = torch.cat([delta, (1.0 - is_last[:, None].float()), is_last[:, None].float()], dim=1)
        y = torch.as_tensor(self.y[rows], device=dev, dtype=torch.long)
        return (packed, torch.from_numpy(counts), stroke, start_xy, who, ordinal, put(t), int(t.max())), y


def normalize_xy(x: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize coordinates to [-1, 1] preserving aspect ratio; return (xy, valid, start, end)."""
    b, l = x.shape[:2]
    idx = torch.arange(l, device=x.device)
    valid = idx[None, :] < length[:, None]
    mask = valid[..., None]
    xy = x[..., :2].float().masked_fill(~mask, 0.0)
    lo = xy.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
    hi = xy.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)
    scale = (hi - lo).amax(-1, keepdim=True).clamp_min(1.0)
    xy = ((2.0 * xy - lo - hi) / scale).masked_fill(~mask, 0.0)
    end = (x[..., 2] > 0.5) & valid
    start = F.pad(end[:, :-1], (1, 0), value=True) & valid
    return xy, valid, start, end


def rasterize_lines_gpu(
    xy: torch.Tensor,
    valid: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    point_weights: torch.Tensor,
    side: int = 128,
    margin: float = 0.08,
    max_steps: int = 44,
    scale_jitter: torch.Tensor | None = None,
    shift_jitter: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable vectorized bilinear line rasterizer on GPU.

    Args:
        xy: (B, L, 2) normalized in [-1, 1].
        valid, start, end: (B, L) bool masks.
        point_weights: (B, L, C) non-negative per-point channel intensities.
    Returns:
        (B, C, side, side) float32 raster in [0, 1].
    """
    b, l, c = point_weights.shape
    dev = xy.device
    coords = xy
    if scale_jitter is not None:
        coords = coords * scale_jitter[:, None, None]
    if shift_jitter is not None:
        coords = coords + shift_jitter[:, None, :]

    half = 0.5 * (side - 3.0) * (1.0 - margin)
    center = 0.5 * (side - 1.0)
    px = (center + half * coords).clamp(1.0, side - 2.001)  # (B, L, 2)

    prev_px = F.pad(px[:, :-1], (0, 0, 1, 0))
    prev_w = F.pad(point_weights[:, :-1], (0, 0, 1, 0))
    is_seg = (~start) & valid
    delta = (px - prev_px) * is_seg[..., None].float()

    seg_len = delta.abs().amax(-1).ceil().clamp(1.0, float(max_steps))  # (B, L)
    # Use dynamic step count for this batch to stay fast
    k_steps = int(seg_len.max().item())
    j = torch.arange(k_steps, device=dev, dtype=torch.float32)  # (K,)
    active = (j[None, None, :] < seg_len[..., None]) & valid[..., None]  # (B, L, K)
    u = (j[None, None, :] / seg_len[..., None]).clamp_max(1.0)  # (B, L, K)

    # Interpolated positions along each segment
    q = px.unsqueeze(2) - u.unsqueeze(-1) * delta.unsqueeze(2)  # (B, L, K, 2)
    q = q.clamp(0.0, side - 1.001)
    base = q.floor()
    dx = q[..., 0] - base[..., 0]
    dy = q[..., 1] - base[..., 1]
    bx = base[..., 0].long()
    by = base[..., 1].long()
    near = by * side + bx  # (B, L, K)

    ix = torch.stack((near, near + 1, near + side, near + side + 1), dim=-1).reshape(b, -1)  # (B, 4*L*K)
    bilin = torch.stack(
        ((1.0 - dx) * (1.0 - dy), dx * (1.0 - dy), (1.0 - dx) * dy, dx * dy), dim=-1
    ) * active.unsqueeze(-1).float()  # (B, L, K, 4)

    # Interpolated channel intensities along each segment
    w_interp = point_weights.unsqueeze(2) + (prev_w - point_weights).unsqueeze(2) * u.unsqueeze(-1)  # (B, L, K, C)
    # Combine bilinear spatial weights with channel weights: (B, L*K*4, C)
    contrib = (bilin.unsqueeze(-1) * w_interp.unsqueeze(3)).reshape(b, -1, c)

    canvas = torch.zeros((b, side * side, c), device=dev, dtype=torch.float32)
    canvas.scatter_add_(1, ix.unsqueeze(-1).expand(-1, -1, c), contrib)
    # Smooth saturation into [0, 1] preserving gradients smoothly
    canvas = 1.0 - torch.exp(-2.0 * canvas)
    return canvas.permute(0, 2, 1).reshape(b, c, side, side)


def render_image_batch(
    x: torch.Tensor,
    length: torch.Tensor,
    mode: str = "gray3",
    side: int = 128,
    training: bool = False,
    rng_gpu: torch.Generator | None = None,
) -> torch.Tensor:
    """Render full-sketch vector batch to 3-channel ImageNet-normalized tensor (B, 3, side, side)."""
    xy, valid, start, end = normalize_xy(x, length)
    b, l = xy.shape[:2]
    dev = xy.device

    scale_j = shift_j = None
    if training and rng_gpu is not None:
        scale_j = 0.88 + 0.24 * torch.rand(b, device=dev, generator=rng_gpu)
        shift_j = (torch.rand((b, 2), device=dev, generator=rng_gpu) - 0.5) * 0.12

    if mode == "gray3":
        w = valid.float().unsqueeze(-1)  # (B, L, 1)
        ink = rasterize_lines_gpu(xy, valid, start, end, w, side=side, scale_jitter=scale_j, shift_jitter=shift_j)
        if training and rng_gpu is not None:
            # Mild thickness variation via 3x3 dilation blend
            dil = F.max_pool2d(ink, 3, stride=1, padding=1)
            alpha = (torch.rand((b, 1, 1, 1), device=dev, generator=rng_gpu) - 0.5).clamp_min(0.0) * 1.4
            ink = ink + alpha * (dil - ink)
        img = ink.expand(-1, 3, -1, -1)
    elif mode == "ours_3ch":
        # Ch0: Full geometry outline
        ch0 = valid.float()
        # Ch1: Stroke-order temporal ramp (1/S .. S/S)
        sid = start.long().cumsum(1).float()
        total_s = sid.amax(1, keepdim=True).clamp_min(1.0)
        ch1 = (sid / total_s) * valid.float()
        # Ch2: Endpoint topology + final-stroke recency emphasis (boosts final strokes + junctions)
        is_recent = (sid >= (total_s - 1.0).clamp_min(1.0)).float()
        is_term = (start | end).float()
        ch2 = (0.25 + 0.45 * is_recent + 0.30 * is_term) * valid.float()

        w = torch.stack((ch0, ch1, ch2), dim=-1)  # (B, L, 3)
        img = rasterize_lines_gpu(xy, valid, start, end, w, side=side, scale_jitter=scale_j, shift_jitter=shift_j)
        if training and rng_gpu is not None:
            # Random mild stroke-thickness dilation (shared across channels to preserve alignment)
            dil = F.max_pool2d(img, 3, stride=1, padding=1)
            alpha = (torch.rand((b, 1, 1, 1), device=dev, generator=rng_gpu) - 0.45).clamp_min(0.0) * 1.5
            img = img + alpha * (dil - img)
    else:
        raise ValueError(f"Unknown render mode: {mode}")

    # Convert to white-background dark-ink convention matching pretrained ImageNet filters
    mean = torch.tensor(IMG_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMG_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    return ((1.0 - img) - mean) / std
