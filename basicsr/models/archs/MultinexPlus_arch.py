# -*- coding: utf-8 -*-
"""
MultinexPlus: Noise-Robust, Frequency-Aware & Highlight-Protected Multi-Prior Retinex
for Ultra-Lightweight Low-Light Image Enhancement.

Key Improvements over Baseline Multinex (all individually toggleable for Ablation Studies):
1. SNR-Aware Noise-Robust Guidance Stack (`use_snr_priors=True`):
   - Computes an analytic local Signal-to-Noise Ratio (SNR) confidence map without extra parameters.
   - Pre-stabilizes ultra-dark noisy regions before division-based chromaticity (r, g, S) and max-value
     (vmax) priors, preventing dark sensor noise amplification while preserving sharp bright edges.
   - Injects the SNR confidence map directly into the luminance guidance stack.
2. Norm-Consistent Multi-Scale Sub-band Fusion (`use_layernorm=True`, `use_subband_msef=True`, `use_rep_conv=True`):
   - Replaces BatchNorm2d with pixel-wise ChannelLayerNorm2d to eliminate small-batch exposure drift.
   - Enhances MSEF with a 1/2-scale low-frequency sub-band depthwise context branch (4x receptive field
     at 1/4 FLOPs) for smooth non-uniform illumination modeling alongside high-frequency detail preservation.
   - Supports train-time Structural Re-parameterization (`RepDWConv3x3`) with `.switch_to_deploy()` to fuse
     multi-branch depthwise convolutions into a single 3x3 depthwise conv at inference.
3. Highlight-Protected Affine-Residual Formulation (`use_highlight_gate=True`):
   - Extends the purely additive delta with soft highlight damping driven by V_max and a bounded
     multiplicative contrast refinement term, preventing over-exposure clipping on streetlamps/HDR regions.
4. Exact Parameter Budget Enforcement (`_fit_param_budget`):
   - Fixes the binary-search final rebuild issue in baseline Multinex so total trainable parameters
     strictly satisfy `count_params(model) <= target_params` (e.g., <= 45,000).
"""

import math
from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def make_act(act):
    if act is None:
        return nn.Identity()
    if isinstance(act, nn.Module):
        return act
    if isinstance(act, str):
        name = act.lower()
        if name in ('silu', 'swish'):
            return nn.SiLU(inplace=True)
        if name in ('relu',):
            return nn.ReLU(inplace=True)
        if name in ('gelu',):
            return nn.GELU()
        if name in ('lrelu', 'leakyrelu'):
            return nn.LeakyReLU(0.1, inplace=True)
        return nn.SiLU(inplace=True)
    if isinstance(act, type):
        return act()
    return nn.SiLU(inplace=True)


class ChannelLayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for (B, C, H, W) tensors without batch-statistic drift."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mu) * torch.rsqrt(var + self.eps)
        return x_norm * self.weight + self.bias


class RepDWConv3x3(nn.Module):
    """
    Structural Re-parameterizable Depthwise 3x3 Convolution:
    - Training: 3x3 DWConv + 1x1 DWConv + Identity residual
    - Inference (`switch_to_deploy()`): single fused 3x3 DWConv (0 extra params / FLOPs!)
    """
    def __init__(self, channels: int, deploy: bool = False):
        super().__init__()
        self.channels = channels
        self.deploy = deploy
        if deploy:
            self.rbr_reparam = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=True)
        else:
            self.dw_3x3 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=True)
            self.dw_1x1 = nn.Conv2d(channels, channels, 1, 1, 0, groups=channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.rbr_reparam(x)
        return self.dw_3x3(x) + self.dw_1x1(x) + x

    def switch_to_deploy(self):
        if self.deploy:
            return
        k3 = self.dw_3x3.weight.data.clone()
        b3 = self.dw_3x3.bias.data.clone() if self.dw_3x3.bias is not None else torch.zeros(self.channels, device=k3.device)

        k1 = F.pad(self.dw_1x1.weight.data, [1, 1, 1, 1])

        k_id = torch.zeros_like(k3)
        k_id[:, 0, 1, 1] = 1.0

        self.rbr_reparam = nn.Conv2d(self.channels, self.channels, 3, 1, 1, groups=self.channels, bias=True).to(k3.device)
        self.rbr_reparam.weight.data = k3 + k1 + k_id
        self.rbr_reparam.bias.data = b3

        del self.dw_3x3
        del self.dw_1x1
        self.deploy = True


class PlusDWSeparableConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, act='SiLU', use_layernorm: bool = True, use_rep_conv: bool = True):
        super().__init__()
        if use_rep_conv and in_ch == out_ch:
            self.dw = RepDWConv3x3(in_ch)
        else:
            self.dw = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.norm = ChannelLayerNorm2d(out_ch) if use_layernorm else nn.BatchNorm2d(out_ch)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.pw(self.dw(x))))


class SEBlock(nn.Module):
    def __init__(self, input_channels: int, reduction_ratio: int = 8):
        super().__init__()
        hidden = max(4, input_channels // reduction_ratio)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(input_channels, hidden)
        self.fc2 = nn.Linear(hidden, input_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = F.silu(self.fc1(y))
        y = torch.tanh(self.fc2(y)).view(b, c, 1, 1)
        return x * y


class SubbandMSEFBlock(nn.Module):
    """
    Multi-Scale Sub-band Squeeze & Excite Fusion Block:
    Combines full-resolution local detail filtering with a 1/2-resolution low-frequency
    illumination sub-band branch (4x spatial receptive field at 1/4 FLOPs).
    """
    def __init__(self, ch: int, reduction_ratio: int = 8, use_subband: bool = True):
        super().__init__()
        self.norm = ChannelLayerNorm2d(ch)
        self.dw_local = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)
        self.use_subband = use_subband
        if use_subband:
            self.dw_low = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)
            self.subband_scale = nn.Parameter(torch.full((1, ch, 1, 1), 0.5))
        self.se_attn = SEBlock(ch, reduction_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        x_spatial = self.dw_local(x_norm)

        if self.use_subband and x.shape[-2] >= 4 and x.shape[-1] >= 4:
            h, w = x_norm.shape[-2], x_norm.shape[-1]
            x_low = F.avg_pool2d(x_norm, kernel_size=2, stride=2, ceil_mode=True)
            x_low = self.dw_low(x_low)
            x_low_up = F.interpolate(x_low, size=(h, w), mode='bilinear', align_corners=False)
            x_spatial = x_spatial + self.subband_scale * x_low_up

        x_chan = self.se_attn(x_norm)
        return x + x_spatial * x_chan


class SNRAwareGuidanceStacks(nn.Module):
    """
    Computes analytic Luminance Stack S_L and Chrominance Stack S_R.
    When `use_snr_priors=True`, suppresses ultra-dark sensor noise spikes prior to
    division-sensitive chromaticity/saturation ratios and injects the SNR confidence map.
    """
    def __init__(self,
                 illum_flags: Optional[Dict[str, bool]] = None,
                 chroma_flags: Optional[Dict[str, bool]] = None,
                 use_snr_priors: bool = True,
                 snr_tau: float = 2.0,
                 eps: float = 1e-4):
        super().__init__()
        default_illum = dict(mean=False, rec709=True, vmax=True, lightness=True, ycgco=False, l2norm=True)
        default_chroma = dict(yuv_uv=False, ycbcr_cbcr=True, opponent=False, chroma_rg=True, hsv_s=True)

        self.use_illum = {**default_illum, **(illum_flags or {})}
        self.use_chroma = {**default_chroma, **(chroma_flags or {})}
        self.use_snr_priors = use_snr_priors
        self.snr_tau = snr_tau
        self.eps = eps

        self.register_buffer("w_rec709", torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1))
        self.register_buffer("w_ycgco", torch.tensor([0.25, 0.5, 0.25]).view(1, 3, 1, 1))
        self.register_buffer("yuv_U", torch.tensor([-0.14713, -0.28886, 0.436]).view(1, 3, 1, 1))
        self.register_buffer("yuv_V", torch.tensor([0.61500, -0.51499, -0.10001]).view(1, 3, 1, 1))
        self.register_buffer("ycbcr_Cb", torch.tensor([-0.168736, -0.331264, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("ycbcr_Cr", torch.tensor([0.5, -0.418688, -0.081312]).view(1, 3, 1, 1))
        self.register_buffer("opp_O1", torch.tensor([1.0, -1.0, 0.0]).view(1, 3, 1, 1) / math.sqrt(2.0))
        self.register_buffer("opp_O2", torch.tensor([1.0, 1.0, -2.0]).view(1, 3, 1, 1) / math.sqrt(6.0))

    def _compute_snr_stabilized_rgb(self, x: torch.Tensor):
        x_pad = F.pad(x, (1, 1, 1, 1), mode='reflect')
        x_mean = F.avg_pool2d(x_pad, kernel_size=3, stride=1)

        diff_pad = F.pad((x - x_mean).abs(), (1, 1, 1, 1), mode='reflect')
        noise_proxy = F.avg_pool2d(diff_pad, kernel_size=3, stride=1).mean(dim=1, keepdim=True)

        luma_mean = (x_mean * self.w_rec709).sum(dim=1, keepdim=True)
        snr = luma_mean / (noise_proxy + 1e-4)
        gamma = snr / (snr + self.snr_tau)  # in [0, 1]

        x_stab = gamma * x + (1.0 - gamma) * x_mean
        return x_stab, gamma

    def forward(self, x: torch.Tensor):
        if self.use_snr_priors:
            x_stab, snr_gamma = self._compute_snr_stabilized_rgb(x)
        else:
            x_stab, snr_gamma = x, None

        R, G, Bc = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        Rs, Gs, Bs = x_stab[:, 0:1], x_stab[:, 1:2], x_stab[:, 2:3]

        # 1. Luminance Guidance Stack
        l_maps = []
        if self.use_illum.get("mean", False):
            l_maps.append((R + G + Bc) / 3.0)
        if self.use_illum.get("rec709", False):
            l_maps.append((x * self.w_rec709).sum(dim=1, keepdim=True))
        if self.use_illum.get("vmax", False):
            vmax_map = torch.maximum(Rs, torch.maximum(Gs, Bs))
            l_maps.append(vmax_map)
        else:
            vmax_map = torch.maximum(Rs, torch.maximum(Gs, Bs))
        if self.use_illum.get("lightness", False):
            mx = torch.maximum(Rs, torch.maximum(Gs, Bs))
            mn = torch.minimum(Rs, torch.minimum(Gs, Bs))
            l_maps.append(0.5 * (mx + mn))
        if self.use_illum.get("ycgco", False):
            l_maps.append((x * self.w_ycgco).sum(dim=1, keepdim=True))
        if self.use_illum.get("l2norm", False):
            l_maps.append(torch.sqrt(R * R + G * G + Bc * Bc + self.eps))
        if self.use_snr_priors and snr_gamma is not None:
            l_maps.append(snr_gamma)

        L_stack = torch.cat(l_maps, dim=1)

        # 2. Chrominance Guidance Stack (using noise-stabilized RGB for division terms)
        c_maps = []
        if self.use_chroma.get("yuv_uv", False):
            c_maps.append((x_stab * self.yuv_U).sum(1, keepdim=True))
            c_maps.append((x_stab * self.yuv_V).sum(1, keepdim=True))
        if self.use_chroma.get("ycbcr_cbcr", False):
            c_maps.append((x_stab * self.ycbcr_Cb).sum(1, keepdim=True))
            c_maps.append((x_stab * self.ycbcr_Cr).sum(1, keepdim=True))
        if self.use_chroma.get("opponent", False):
            c_maps.append((x_stab * self.opp_O1).sum(1, keepdim=True))
            c_maps.append((x_stab * self.opp_O2).sum(1, keepdim=True))
        if self.use_chroma.get("chroma_rg", False):
            denom = (Rs + Gs + Bs).clamp_min(self.eps)
            c_maps.append(Rs / denom)
            c_maps.append(Gs / denom)
        if self.use_chroma.get("hsv_s", False):
            mx = torch.maximum(Rs, torch.maximum(Gs, Bs))
            mn = torch.minimum(Rs, torch.minimum(Gs, Bs))
            c_maps.append((mx - mn) / mx.clamp_min(self.eps))

        C_stack = torch.cat(c_maps, dim=1)
        return L_stack, C_stack, vmax_map


class MultinexPlus(nn.Module):
    """
    Improved Ultra-Lightweight Multi-Prior Retinex Architecture (MultinexPlus).
    Automatically discovered by BasicSR via `type: MultinexPlus`.
    """
    def __init__(self,
                 in_ch: int = 3,
                 out_ch: int = 3,
                 base_channels: int = 40,
                 width_mult: float = 1.5,
                 target_params: Optional[int] = 45000,
                 reduction_ratio: int = 8,
                 act: str = 'SiLU',
                 illum_flags: Optional[Dict[str, bool]] = None,
                 chroma_flags: Optional[Dict[str, bool]] = None,
                 illum_mid: int = 3,
                 chroma_mid: int = 3,
                 use_illum_attn: bool = True,
                 use_chroma_attn: bool = True,
                 # --- MultinexPlus Innovation Switches (for clean Ablation Studies) ---
                 use_snr_priors: bool = True,
                 use_layernorm: bool = True,
                 use_subband_msef: bool = True,
                 use_rep_conv: bool = True,
                 use_highlight_gate: bool = True,
                 retinex_residual: bool = True,
                 eps: float = 1e-4):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base_channels = base_channels
        self.width_mult = width_mult
        self.reduction_ratio = reduction_ratio
        self.act = act
        self.illum_mid = illum_mid
        self.chroma_mid = chroma_mid
        self.use_illum_attn = use_illum_attn
        self.use_chroma_attn = use_chroma_attn

        self.use_snr_priors = use_snr_priors
        self.use_layernorm = use_layernorm
        self.use_subband_msef = use_subband_msef
        self.use_rep_conv = use_rep_conv
        self.use_highlight_gate = use_highlight_gate
        self.retinex_residual = retinex_residual

        self.guidance = SNRAwareGuidanceStacks(
            illum_flags=illum_flags,
            chroma_flags=chroma_flags,
            use_snr_priors=use_snr_priors,
            eps=eps,
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 8, 8)
            l_s, c_s, _ = self.guidance(dummy)
            self.K_L = l_s.shape[1]
            self.K_C = c_s.shape[1]

        init_C = max(8, int(round(self.base_channels * self.width_mult)))
        self._build_layers(init_C)

        if target_params is not None:
            self._fit_param_budget(target_params)

    def _make_block(self, c: int) -> nn.Module:
        return nn.Sequential(
            SubbandMSEFBlock(c, self.reduction_ratio, use_subband=self.use_subband_msef),
            PlusDWSeparableConv(
                c, c, act=self.act,
                use_layernorm=self.use_layernorm,
                use_rep_conv=self.use_rep_conv,
            ),
            SubbandMSEFBlock(c, self.reduction_ratio, use_subband=self.use_subband_msef),
        )

    def _make_stack_blocks(self, c: int, depth: int) -> nn.Module:
        return nn.Sequential(*[self._make_block(c) for _ in range(depth)]) if depth > 0 else nn.Identity()

    def _build_layers(self, C: int):
        self.C = C
        self.illum_stem = nn.Conv2d(self.K_L, C, kernel_size=1, bias=True)
        self.chroma_stem = nn.Conv2d(self.K_C, C, kernel_size=1, bias=True)

        # Component-wise Attention (CWA)
        if self.use_illum_attn:
            self.illum_att = nn.Conv2d(self.K_L, self.K_L, kernel_size=7, padding=3, groups=self.K_L, bias=True)
            self.illum_att_proj = nn.Conv2d(self.K_L, C, kernel_size=1, bias=False)
        if self.use_chroma_attn:
            self.chroma_att = nn.Conv2d(self.K_C, self.K_C, kernel_size=7, padding=3, groups=self.K_C, bias=True)
            self.chroma_att_proj = nn.Conv2d(self.K_C, C, kernel_size=1, bias=False)

        self.illum_pre_seq = self._make_stack_blocks(C, self.illum_mid)
        self.illum_mid_seq = self._make_stack_blocks(C, self.illum_mid)

        self.chroma_pre_seq = self._make_stack_blocks(C, self.chroma_mid)
        self.chroma_mid_seq = self._make_stack_blocks(C, self.chroma_mid)

        self.head_luma = nn.Conv2d(C, 1, kernel_size=1, bias=True)
        self.head_chroma = nn.Conv2d(C, self.out_ch, kernel_size=1, bias=True)

        if self.use_highlight_gate:
            self.head_gain = nn.Conv2d(C, 1, kernel_size=1, bias=True)
            nn.init.zeros_(self.head_gain.weight)
            nn.init.zeros_(self.head_gain.bias)
            self.hl_damp_logit = nn.Parameter(torch.tensor(-1.0))  # sigmoid(-1) ~ 0.27 initial damping

    def _fit_param_budget(self, target_params: int):
        best_c = 8
        for c_cand in range(8, 96):
            self._build_layers(c_cand)
            if count_params(self) <= target_params:
                best_c = c_cand
            else:
                break
        # Strictly rebuild once at best_c so count_params(self) <= target_params is guaranteed
        self._build_layers(best_c)
        print(f"[MultinexPlus] Auto-fitted C = {self.C}, Trainable Params = {count_params(self):,} (budget <= {target_params:,})")

    def switch_to_deploy(self):
        """Fuse all RepDWConv3x3 blocks into single 3x3 depthwise convolutions for fast deployment."""
        for m in self.modules():
            if isinstance(m, RepDWConv3x3):
                m.switch_to_deploy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb_in = x
        L_stack, C_stack, vmax_map = self.guidance(x)

        fL = self.illum_pre_seq(self.illum_stem(L_stack))
        fC = self.chroma_pre_seq(self.chroma_stem(C_stack))

        if self.use_illum_attn:
            L_mask = torch.sigmoid(self.illum_att_proj(self.illum_att(L_stack)))
            fL = fL * L_mask
        fL = self.illum_mid_seq(fL)

        if self.use_chroma_attn:
            C_mask = torch.sigmoid(self.chroma_att_proj(self.chroma_att(C_stack)))
            fC = fC * C_mask
        fC = self.chroma_mid_seq(fC)

        delta_L = self.head_luma(fL)      # (B, 1, H, W)
        delta_R = self.head_chroma(fC)    # (B, 3, H, W)
        delta_I = delta_L * delta_R

        if self.use_highlight_gate:
            # Softly attenuate additive boost on already-bright pixels to prevent highlight clipping,
            # while allowing bounded multiplicative local contrast recovery.
            alpha = torch.sigmoid(self.hl_damp_logit)
            hl_weight = 1.0 - alpha * (vmax_map * vmax_map)
            gain = 0.25 * torch.tanh(self.head_gain(fL))
            out = rgb_in * (1.0 + gain) + delta_I * hl_weight
        elif self.retinex_residual:
            out = rgb_in + delta_I
        else:
            out = delta_I

        return out

    def param_count(self) -> int:
        return count_params(self)
