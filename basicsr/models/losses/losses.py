import os
import torch
from torch import nn as nn
from torch.nn import functional as F
import numpy as np
from pytorch_msssim import ms_ssim
import torchvision.models as models

from basicsr.models.losses.loss_util import weighted_loss

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')

@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        local_vgg_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', '..', '..', 'pretrained_weights', 'vgg19_features16.pth')
        )
        if os.path.isfile(local_vgg_path):
            vgg = models.vgg19(weights=None).features[:16]
            vgg.load_state_dict(torch.load(local_vgg_path, map_location='cpu'), strict=True)
        else:
            vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:16]
        self.loss_model = vgg.eval()
        
        for p in self.loss_model.parameters():
            p.requires_grad = False

    def forward(self, y_true, y_pred):
        device = next(self.loss_model.parameters()).device
        y_true = y_true.to(device)
        y_pred = y_pred.to(device)

        return F.mse_loss(self.loss_model(y_true), self.loss_model(y_pred))

def multiscale_ssim_loss(y_true, y_pred, max_val=1.0):
    return 1.0 - ms_ssim(y_true, y_pred, data_range=max_val, size_average=True, weights=[0.99, 0.009, 0.001], win_size=5)

class HybridLoss(nn.Module):
    def __init__(self, w_pixloss=1.0, w_perc=0.01, w_msssim=0.2):
        super(HybridLoss, self).__init__()
        if w_pixloss != 0:
            self.pixel_loss = MSELoss()
        else:
            print('not using MSE Loss')
        
        if w_perc != 0:
            self.perceptual_loss_model = None
        else:
            print('not using Perc Loss')

        if w_msssim != 0:
            self.ms_ssim_loss = multiscale_ssim_loss
        else:
            print('not using SSIM Loss')
        

        self.w_pixloss = w_pixloss
        self.w_perc = w_perc
        self.w_msssim = w_msssim

    def forward(self, y_true, y_pred):
        total_loss = 0

        if self.w_pixloss != 0:
            pixel_l = self.pixel_loss(y_true, y_pred)
            total_loss += self.w_pixloss * pixel_l
        
        if self.w_perc != 0:
            if self.perceptual_loss_model is None:
                self.perceptual_loss_model = VGGPerceptualLoss().to(y_true.device)
            perc_l = self.perceptual_loss_model(y_true, y_pred)
            total_loss += self.w_perc*perc_l 
        
        if self.w_msssim != 0:
            ms_ssim_l = self.ms_ssim_loss(y_true, y_pred)
            total_loss += self.w_msssim*ms_ssim_l

        return torch.mean(total_loss)

class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction)

class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * mse_loss(
            pred, target, weight, reduction=self.reduction)

class PSNRLoss(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean', toY=False):
        super(PSNRLoss, self).__init__()
        assert reduction == 'mean'
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def forward(self, pred, target):
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.

            pred, target = pred / 255., target / 255.
            pass
        assert len(pred.size()) == 4

        return self.loss_weight * self.scale * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()

class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        # loss = torch.sum(torch.sqrt(diff * diff + self.eps))
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))
        return loss


class EnhancedHybridLoss(nn.Module):
    """
    Enhanced Hybrid Loss for MultinexPlus (zero extra inference cost):
    - Pixel Fidelity: Charbonnier (smooth L1) + MSE
    - Structural Similarity: Multi-scale SSIM (MS-SSIM)
    - Perceptual Quality: VGG19 feature distance
    - Frequency Supervision (`w_fft`): 2D RFFT amplitude (illumination) & phase (structure) L1 loss
    - Chromatic Consistency (`w_color`): RGB vector cosine angle loss to suppress color shifts
    """
    def __init__(self,
                 w_pixloss=1.0,
                 w_charb=0.5,
                 w_msssim=0.2,
                 w_perc=0.01,
                 w_fft=0.05,
                 w_color=0.1):
        super().__init__()
        self.w_pixloss = w_pixloss
        self.w_charb = w_charb
        self.w_msssim = w_msssim
        self.w_perc = w_perc
        self.w_fft = w_fft
        self.w_color = w_color

        self.mse = MSELoss()
        self.charb = CharbonnierLoss(eps=1e-3)
        self.perceptual_loss_model = None

    def _fft_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = torch.fft.rfft2(pred.float(), norm='ortho')
        targ_f = torch.fft.rfft2(target.float(), norm='ortho')
        amp_loss = F.l1_loss(torch.abs(pred_f), torch.abs(targ_f))
        real_imag_loss = F.l1_loss(torch.view_as_real(pred_f), torch.view_as_real(targ_f))
        return 0.5 * (amp_loss + real_imag_loss)

    def _color_cosine_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cos_sim = F.cosine_similarity(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0), dim=1, eps=1e-6)
        return torch.mean(1.0 - cos_sim)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        pred_clamped = pred.clamp(0.0, 1.0)

        if self.w_pixloss > 0:
            total_loss = total_loss + self.w_pixloss * self.mse(pred, target)
        if self.w_charb > 0:
            total_loss = total_loss + self.w_charb * self.charb(pred, target)
        if self.w_msssim > 0:
            total_loss = total_loss + self.w_msssim * multiscale_ssim_loss(target, pred_clamped)
        if self.w_perc > 0:
            if self.perceptual_loss_model is None:
                self.perceptual_loss_model = VGGPerceptualLoss().to(target.device)
            total_loss = total_loss + self.w_perc * self.perceptual_loss_model(target, pred_clamped)
        if self.w_fft > 0:
            total_loss = total_loss + self.w_fft * self._fft_loss(pred, target)
        if self.w_color > 0:
            total_loss = total_loss + self.w_color * self._color_cosine_loss(pred, target)

        return total_loss



