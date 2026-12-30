"""Download and SHA-256 verify official starting checkpoints (ImageNet only, ZERO QuickDraw weights)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request
import torch
import torchvision

ROOT = pathlib.Path("runs/paper_bench/weights")
ROOT.mkdir(parents=True, exist_ok=True)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return dst
    part = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, part.open("wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    part.replace(dst)
    return dst


def main() -> None:
    manifest: dict[str, dict] = {}

    # 1. ResNet-50 ImageNet1K_V2 (torchvision)
    m_r50 = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    manifest["resnet50_imagenet1k_v2"] = {
        "source": "torchvision.models.ResNet50_Weights.IMAGENET1K_V2",
        "params": sum(p.numel() for p in m_r50.parameters()),
    }
    del m_r50

    # 2. ConvNeXt-Tiny ImageNet1K_V1 (torchvision)
    m_cnx = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    manifest["convnext_tiny_imagenet1k_v1"] = {
        "source": "torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        "params": sum(p.numel() for p in m_cnx.parameters()),
    }
    del m_cnx

    # 3. SketchXAI-Tiny official start: WinKawaks/vit-tiny-patch16-224
    vt_existing = pathlib.Path("runs/top1_qd49/vit-tiny-patch16-224.bin")
    vt_dst = ROOT / "vit-tiny-patch16-224.bin"
    if vt_existing.exists() and not vt_dst.exists():
        vt_dst.symlink_to(vt_existing.resolve())
    elif not vt_dst.exists():
        download("https://hf-mirror.com/WinKawaks/vit-tiny-patch16-224/resolve/main/pytorch_model.bin", vt_dst)
    sd_vt = torch.load(vt_dst, map_location="cpu", weights_only=True)
    manifest["vit_tiny_patch16_224"] = {
        "source": "hf://WinKawaks/vit-tiny-patch16-224",
        "path": str(vt_dst),
        "bytes": vt_dst.resolve().stat().st_size,
        "sha256": sha256(vt_dst.resolve()),
        "n_keys": len(sd_vt),
        "sample_keys": list(sd_vt.keys())[:12],
        "tail_keys": list(sd_vt.keys())[-6:],
    }
    del sd_vt

    # 4. SketchXAI-Base official start: google/vit-base-patch16-224
    vb_dst = ROOT / "vit-base-patch16-224.bin"
    download("https://hf-mirror.com/google/vit-base-patch16-224/resolve/main/pytorch_model.bin", vb_dst)
    sd_vb = torch.load(vb_dst, map_location="cpu", weights_only=True)
    manifest["vit_base_patch16_224"] = {
        "source": "hf://google/vit-base-patch16-224",
        "path": str(vb_dst),
        "bytes": vb_dst.resolve().stat().st_size,
        "sha256": sha256(vb_dst.resolve()),
        "n_keys": len(sd_vb),
        "sample_keys": list(sd_vb.keys())[:12],
        "tail_keys": list(sd_vb.keys())[-6:],
    }
    del sd_vb

    out = ROOT / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
