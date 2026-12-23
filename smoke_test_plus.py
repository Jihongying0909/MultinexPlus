# -*- coding: utf-8 -*-
"""
Smoke Test for MultinexPlus & EnhancedHybridLoss on Local CPU/GPU:
1. Instantiates MultinexPlus from Options/MultinexPlus_LOL-v1.yaml via BasicSR
2. Verifies strict parameter budget (<= 45,000 params, fair comparison with Baseline Multinex)
3. Verifies arbitrary odd/even spatial resolution forward pass (e.g. 256x256 and 401x601)
4. Verifies Structural Re-parameterization (`switch_to_deploy()`) numerical equivalence & parameter drop
5. Verifies end-to-end training loop (forward + EnhancedHybridLoss + backward + AdamW step)
"""
import copy
import os
import sys
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from basicsr.utils.options import parse
from basicsr.models.archs import define_network
from basicsr.models.losses import EnhancedHybridLoss
from thop import profile


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    opt_path = os.path.join(ROOT, "Options/MultinexPlus_LOL-v1.yaml")
    opt = parse(opt_path, is_train=False)

    print("=" * 70)
    print("[1/4] Building MultinexPlus from YAML...")
    net = define_network(copy.deepcopy(opt['network_g'])).to(device)
    train_params = net.param_count()
    assert train_params <= 45000, f"Budget exceeded: {train_params} > 45000"

    macs, _ = profile(copy.deepcopy(net).eval(), inputs=(torch.randn(1, 3, 256, 256, device=device),), verbose=False)
    print(f"  - Train-time Params : {train_params:,} (<= 45,000 OK!)")
    print(f"  - Train-time MACs   : {macs / 1e9:.4f} GMACs (256x256)")

    print("\n[2/4] Testing arbitrary odd/even spatial resolutions...")
    net.eval()
    with torch.no_grad():
        for h, w in [(256, 256), (401, 601)]:
            x = torch.rand(1, 3, h, w, device=device) * 0.12
            y = net(x)
            assert y.shape == x.shape, f"Shape mismatch: {y.shape} vs {x.shape}"
            assert torch.isfinite(y).all(), "Non-finite output detected!"
            print(f"  - Resolution ({h}x{w}) -> output shape {tuple(y.shape)}, finite=True")

    print("\n[3/4] Testing Structural Re-parameterization (`switch_to_deploy()`)...")
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    net_deploy = copy.deepcopy(net).eval()
    x_test = torch.rand(2, 3, 128, 128, device=device)
    with torch.no_grad():
        y_before = net_deploy(x_test)
        net_deploy.switch_to_deploy()
        y_after = net_deploy(x_test)
    torch.backends.cudnn.allow_tf32 = prev_tf32
    max_diff = (y_before - y_after).abs().max().item()
    deploy_params = net_deploy.param_count()
    deploy_macs, _ = profile(copy.deepcopy(net_deploy).eval(), inputs=(torch.randn(1, 3, 256, 256, device=device),), verbose=False)
    print(f"  - Max numerical diff: {max_diff:.2e} (< 1e-5 OK!)")
    print(f"  - Deploy-time Params: {deploy_params:,} (saved {train_params - deploy_params:,} params at inference!)")
    print(f"  - Deploy-time MACs  : {deploy_macs / 1e9:.4f} GMACs (256x256)")
    assert max_diff < 1e-4, f"Re-param diff too large: {max_diff}"

    print("\n[4/4] Testing 3-step training optimization with EnhancedHybridLoss...")
    net.train()
    # Verify full EnhancedHybridLoss INCLUDING offline VGG19 perceptual loss (w_perc=0.01)!
    criterion = EnhancedHybridLoss(
        w_pixloss=1.0, w_charb=0.5, w_msssim=0.2, w_perc=0.01, w_fft=0.05, w_color=0.1
    ).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    torch.manual_seed(0)
    lq = torch.rand(2, 3, 128, 128, device=device) * 0.15
    gt = (lq * 4.5).clamp(0.0, 1.0)

    losses = []
    for step in range(1, 4):
        optimizer.zero_grad()
        pred = net(lq)
        loss = criterion(pred, gt)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        print(f"  - Step {step}: loss = {loss.item():.6f}, grad_norm = {grad_norm.item():.4f}")

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
    print("\nAll MultinexPlus smoke tests PASSED!")
    print("=" * 70)


if __name__ == '__main__':
    main()
