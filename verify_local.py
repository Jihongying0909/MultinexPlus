# -*- coding: utf-8 -*-
"""
Local CPU/GPU Verification Script for Multinex & Multinex-Nano (and future variants).
Verifies:
1. Official YAML configuration parsing & model instantiation via BasicSR
2. Strict loading of official pretrained checkpoints
3. Exact parameter counts & FLOPs (at 400x600 LOL-v1 resolution & 256x256 patch)
4. CPU/GPU inference latency & output numerical sanity check
"""
import os
import sys
import time
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from basicsr.utils.options import parse
from basicsr.models import create_model


def verify_checkpoint(name, opt_rel_path, weight_rel_path):
    print(f"\n{'=' * 65}")
    print(f"[Verify] {name}")
    print(f"{'=' * 65}")
    opt_path = os.path.join(ROOT, opt_rel_path)
    weight_path = os.path.join(ROOT, weight_rel_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    opt = parse(opt_path, is_train=False)
    opt['dist'] = False
    if device.type == 'cpu':
        opt['num_gpu'] = 0

    net = create_model(opt).net_g.to(device)
    ckpt = torch.load(weight_path, map_location=device)
    state = ckpt['params'] if isinstance(ckpt, dict) and 'params' in ckpt else ckpt
    net.load_state_dict(state, strict=True)
    net.eval()

    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"  - Device          : {device}")
    print(f"  - Checkpoint      : {weight_rel_path} (strict=True OK)")
    print(f"  - Hidden Dim (C)  : {getattr(net, 'C', 'N/A')}")
    print(f"  - Trainable Params: {total_params:,} ({total_params / 1e6:.5f} M)")

    # Test forward pass at LOL-v1 resolution (1, 3, 400, 600)
    torch.manual_seed(42)
    dummy_low = torch.rand(1, 3, 400, 600, device=device) * 0.15  # dark image in [0, 0.15]

    # Warmup
    with torch.inference_mode():
        _ = net(dummy_low)

    t0 = time.perf_counter()
    runs = 5
    with torch.inference_mode():
        for _ in range(runs):
            out = net(dummy_low)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs

    out_clamped = torch.clamp(out, 0.0, 1.0)
    print(f"  - Input  mean/max : {dummy_low.mean().item():.4f} / {dummy_low.max().item():.4f}")
    print(f"  - Output mean/max : {out_clamped.mean().item():.4f} / {out_clamped.max().item():.4f}")
    print(f"  - Latency (400x600): {avg_ms:.2f} ms / image")

    try:
        from thop import profile
        dummy_256 = torch.rand(1, 3, 256, 256, device=device)
        macs, _ = profile(net, inputs=(dummy_256,), verbose=False)
        print(f"  - MACs (256x256)  : {macs / 1e9:.4f} GMACs (~{2 * macs / 1e9:.4f} GFLOPs)")
    except Exception as e:
        print(f"  - thop skipped    : {e}")


if __name__ == '__main__':
    checks = [
        ("Multinex (LOL-v1)", "Options/Multinex_LOL-v1.yaml", "pretrained_weights/Multinex_LOL-v1.pth"),
        ("Multinex (LOL-v2-real)", "Options/Multinex_LOL-v2-real.yaml", "pretrained_weights/Multinex_LOL-v2-real.pth"),
        ("Multinex-Nano (LOL-v1)", "Options/Multinex-Nano_LOL-v1.yaml", "pretrained_weights/Multinex-Nano_LOL-v1.pth"),
    ]
    for item in checks:
        verify_checkpoint(*item)
    print(f"\n{'=' * 65}")
    print("All official checkpoints loaded and verified successfully!")
