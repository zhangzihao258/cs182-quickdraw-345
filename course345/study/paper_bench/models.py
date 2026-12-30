"""Faithful implementations of published QuickDraw-345 architectures and Ours visual baselines.

Zero QuickDraw pretrained weights are ever loaded. Every published baseline starts from
its exact paper/official-repo initialization (ImageNet weights where specified, or scratch).
"""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence
import torchvision

from data import NUM_CLASSES, normalize_xy, rasterize_lines_gpu

try:
    from study.seq_fast import PointClassifier
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from study.seq_fast import PointClassifier

WEIGHT_DIR = Path("runs/paper_bench/weights")


# ---------------------------------------------------------------------------
# 1. SketchXAI (Qu et al., CVPR 2023) — faithful to WinKawaks/SketchXAI
# ---------------------------------------------------------------------------
class HFViTLayer(nn.Module):
    """Exact Pre-LN ViT layer matching HuggingFace ViTModel (eps=1e-12, GELU)."""

    def __init__(self, dim: int, num_heads: int, attn_drop: float = 0.1, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.layernorm_before = nn.LayerNorm(dim, eps=1e-12)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.attn_drop = attn_drop
        self.out_dense = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.layernorm_after = nn.LayerNorm(dim, eps=1e-12)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor, key_valid_mask: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.layernorm_before(x)
        q = self.query(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        # key_valid_mask: (B, 1, 1, N) bool where True = attend
        dp = self.attn_drop if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_valid_mask, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(b, n, c)
        x = x + self.proj_drop(self.out_dense(y))
        m = self.layernorm_after(x)
        x = x + self.proj_drop(self.fc2(F.gelu(self.fc1(m))))
        return x


class SketchXAINet(nn.Module):
    """CVPR 2023 SketchXAI: per-stroke 2-layer BiLSTM (sum) + location + order -> 12-layer HF ViT."""

    def __init__(self, variant: str = "tiny", max_stroke: int = 196,
                 emb_drop: float = 0.1, attn_drop: float = 0.1):
        super().__init__()
        assert variant in ("tiny", "base")
        self.variant = variant
        dim = 192 if variant == "tiny" else 768
        heads = 3 if variant == "tiny" else 12
        self.dim = dim

        self.rnn = nn.LSTM(4, dim // 2, num_layers=2, bidirectional=True)
        self.location_embeddings = nn.Linear(2, dim)
        self.order_embeddings = nn.Embedding(max_stroke, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.emb_dropout = nn.Dropout(emb_drop)

        self.layers = nn.ModuleList([HFViTLayer(dim, heads, attn_drop=attn_drop) for _ in range(12)])
        self.layernorm = nn.LayerNorm(dim, eps=1e-12)
        self.classifier = nn.Linear(dim, NUM_CLASSES)

        nn.init.normal_(self.order_embeddings.weight, std=0.02)
        nn.init.normal_(self.location_embeddings.weight, std=0.02)
        nn.init.zeros_(self.location_embeddings.bias)
        self.loaded_tensors = self._load_official_hf_init(variant)

    def _load_official_hf_init(self, variant: str) -> int:
        fname = "vit-tiny-patch16-224.bin" if variant == "tiny" else "vit-base-patch16-224.bin"
        ckpt_path = WEIGHT_DIR / fname
        assert ckpt_path.exists(), f"Missing official init checkpoint: {ckpt_path}"
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        mapped: dict[str, torch.Tensor] = {
            "cls_token": sd["vit.embeddings.cls_token"],
            "layernorm.weight": sd["vit.layernorm.weight"],
            "layernorm.bias": sd["vit.layernorm.bias"],
        }
        for i in range(12):
            p = f"vit.encoder.layer.{i}"
            q = f"layers.{i}"
            pairs = [
                ("layernorm_before", "layernorm_before"),
                ("attention.attention.query", "query"),
                ("attention.attention.key", "key"),
                ("attention.attention.value", "value"),
                ("attention.output.dense", "out_dense"),
                ("layernorm_after", "layernorm_after"),
                ("intermediate.dense", "fc1"),
                ("output.dense", "fc2"),
            ]
            for src_k, dst_k in pairs:
                for suf in ("weight", "bias"):
                    mapped[f"{q}.{dst_k}.{suf}"] = sd[f"{p}.{src_k}.{suf}"]
        missing, extra = self.load_state_dict(mapped, strict=False)
        assert not extra, f"Unexpected keys: {extra}"
        assert len(mapped) == 195, f"Expected 195 HF ViT tensors, got {len(mapped)}"
        assert all(k.startswith(("rnn.", "location_embeddings.", "order_embeddings.", "classifier.")) for k in missing), missing
        for k, v in mapped.items():
            assert torch.equal(v, self.state_dict()[k]), f"Tensor mismatch on {k}"
        return len(mapped)

    def param_groups(self, trunk_lr: float, new_lr: float) -> list[dict]:
        trunk, new = [], []
        for k, p in self.named_parameters():
            if k.startswith(("layers.", "layernorm.", "cls_token")):
                trunk.append(p)
            else:
                new.append(p)
        return [{"params": trunk, "lr": trunk_lr}, {"params": new, "lr": new_lr}]

    def forward(self, packed, counts, stroke, start_xy, who, ordinal, t, max_n):
        b = len(t)
        z = start_xy.new_zeros((len(start_xy), self.dim))
        with torch.autocast(packed.device.type, enabled=False):
            out, _ = self.rnn(PackedSequence(packed.float(), counts))
            z = z.index_add_(0, stroke, out.data)
        z = z + self.location_embeddings(start_xy) + self.order_embeddings(ordinal)
        h = z.new_zeros((b, max_n, self.dim))
        h[who, ordinal] = z
        h = torch.cat([self.cls_token.expand(b, -1, -1).to(h.dtype), h], dim=1)
        h = self.emb_dropout(h)
        mask = (torch.arange(max_n + 1, device=h.device)[None, :] <= t[:, None])[:, None, None, :]
        for layer in self.layers:
            h = layer(h, mask)
        feat = self.layernorm(h[:, 0])
        return self.classifier(feat)


# ---------------------------------------------------------------------------
# 2. Sketch-R2CNN (Li et al., IEEE TVCG 2020) — faithful to craigleili/Sketch-R2CNN
# ---------------------------------------------------------------------------
class SketchR2CNNNet(nn.Module):
    """2-layer BiLSTM (hidden=512) -> 8-ch differentiable neural line raster -> ImageNet ResNet-50."""

    def __init__(self, intensity_channels: int = 8, side: int = 128, pretrained_cnn: bool = True):
        super().__init__()
        self.side = side
        self.intensity_channels = intensity_channels
        # Exact official SeqEncoder: input=(dx, dy, pen_state), 2-layer BiLSTM hidden=512
        self.rnn = nn.LSTM(
            input_size=3, hidden_size=512, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1
        )
        self.attend_fc = nn.Linear(1024, intensity_channels)

        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained_cnn else None
        cnn = torchvision.models.resnet50(weights=weights)
        # Official modelzoo.py: replace conv1 for intensity_channels=8, keep pretrained bn1 + layer1..4
        cnn.conv1 = nn.Conv2d(intensity_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(cnn.conv1.weight, mode="fan_out", nonlinearity="relu")
        cnn.fc = nn.Linear(2048, NUM_CLASSES)
        self.cnn = cnn

    def param_groups(self, trunk_lr: float, new_lr: float) -> list[dict]:
        trunk, new = [], []
        for k, p in self.named_parameters():
            if k.startswith(("cnn.bn1.", "cnn.layer1.", "cnn.layer2.", "cnn.layer3.", "cnn.layer4.")):
                trunk.append(p)
            else:
                new.append(p)
        return [{"params": trunk, "lr": trunk_lr}, {"params": new, "lr": new_lr}]

    def forward(self, x: torch.Tensor, length: torch.Tensor, rng_gpu: torch.Generator | None = None) -> torch.Tensor:
        xy, valid, start, end = normalize_xy(x, length)
        # Official points3_offset: (dx, dy, is_stroke_end)
        prev_xy = F.pad(xy[:, :-1], (0, 0, 1, 0))
        dxy = (xy - prev_xy) * valid[..., None].float()
        dxy[:, 0] = 0.0
        pts_off = torch.cat((dxy, end.float().unsqueeze(-1)), dim=-1)

        with torch.autocast(x.device.type, enabled=False):
            packed = pack_padded_sequence(pts_off.float(), length.cpu(), batch_first=True, enforce_sorted=False)
            h_packed, _ = self.rnn(packed)
            intensities_packed = PackedSequence(
                torch.sigmoid(self.attend_fc(h_packed.data)),
                h_packed.batch_sizes, h_packed.sorted_indices, h_packed.unsorted_indices
            )
            intensities, _ = pad_packed_sequence(intensities_packed, batch_first=True, total_length=x.size(1))
            intensities = intensities * valid[..., None].float()

            scale_j = shift_j = None
            if self.training and rng_gpu is not None:
                b = x.size(0)
                scale_j = 0.90 + 0.20 * torch.rand(b, device=x.device, generator=rng_gpu)
                shift_j = (torch.rand((b, 2), device=x.device, generator=rng_gpu) - 0.5) * 0.10

            images = rasterize_lines_gpu(
                xy.float(), valid, start, end, intensities, side=self.side,
                scale_jitter=scale_j, shift_jitter=shift_j
            )
        return self.cnn(images.contiguous(memory_format=torch.channels_last))


# ---------------------------------------------------------------------------
# 3. Sketch-a-Net (Yu et al., IJCV 2017) — classic large-kernel sketch CNN (scratch)
# ---------------------------------------------------------------------------
class SketchANet(nn.Module):
    """Classic Sketch-a-Net large-kernel architecture (with BN for stable 345-way training)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=15, stride=3, padding=2, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 128, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(256 * 9, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(img))


# ---------------------------------------------------------------------------
# 4. Pretrained Vision Backbones: Vanilla ResNet-50 vs Ours-Vision-R50 vs Ours-Vision-ConvNeXt
# ---------------------------------------------------------------------------
class PretrainedResNet50(nn.Module):
    """Exact same ResNet-50 ImageNet1K_V2 backbone used by both vanilla_r50 and ours_r50."""

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        self.net.fc = nn.Linear(2048, NUM_CLASSES)

    def param_groups(self, trunk_lr: float, new_lr: float) -> list[dict]:
        trunk = [p for k, p in self.net.named_parameters() if not k.startswith("fc.")]
        head = list(self.net.fc.parameters())
        return [{"params": trunk, "lr": trunk_lr}, {"params": head, "lr": new_lr}]

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.net(img.contiguous(memory_format=torch.channels_last))


class PretrainedConvNeXtTiny(nn.Module):
    """Modern ImageNet1K_V1 ConvNeXt-Tiny backbone for Ours-Vision-ConvNeXt (retains 3-ch stem)."""

    def __init__(self):
        super().__init__()
        self.net = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.net.classifier[2] = nn.Linear(768, NUM_CLASSES)

    def param_groups(self, trunk_lr: float, new_lr: float) -> list[dict]:
        trunk = [p for k, p in self.net.named_parameters() if not k.startswith("classifier.2.")]
        head = list(self.net.classifier[2].parameters())
        return [{"params": trunk, "lr": trunk_lr}, {"params": head, "lr": new_lr}]

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.net(img.contiguous(memory_format=torch.channels_last))


def build_model(name: str) -> nn.Module:
    if name == "sketchxai_tiny":
        return SketchXAINet("tiny")
    if name == "sketchxai_base":
        return SketchXAINet("base")
    if name == "sketch_r2cnn":
        return SketchR2CNNNet(intensity_channels=8, side=128, pretrained_cnn=True)
    if name == "sketchanet":
        return SketchANet()
    if name in ("vanilla_r50", "ours_r50"):
        return PretrainedResNet50()
    if name == "ours_convnext":
        return PretrainedConvNeXtTiny()
    if name == "ours_coord":
        return PointClassifier("transformer")
    raise ValueError(f"Unknown model: {name}")
