import torch
import math
from torch import nn
from einops import rearrange
import torch.nn.functional as F


def MseLoss(x,y):
    return F.mse_loss(x, y, reduction='none')

def CosSimLoss(x,y):
    return F.cosine_similarity(x, y, dim=-1)

def NLLLoss(base, variance):
    variance = variance.clamp_min(1.0e-6)
    return base / variance + torch.log(variance)

def DSSIMLoss(imgx, imgy, window_size=11):
    
    img1 = rearrange(imgx, "B C (N PH PW) -> (N B) C PH PW",PH =3, PW=3)
    img2 = rearrange(imgy, "B C (N PH PW) -> (N B) C PH PW",PH =3, PW=3)
    
    sigma = 1.5
    channel = img1.size(-3)
    # Create window
    gauss = torch.Tensor(
        [
            math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    _1D_window = (gauss / gauss.sum()).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    window = window.to(img1.device).type_as(img1)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )
    sigma1 = torch.sqrt(torch.clamp(sigma1_sq, min=1e-6))  # clamp prevents sqrt(0) or negative values
    sigma2 = torch.sqrt(torch.clamp(sigma2_sq, min=1e-6))

    C1 = 0.01**2
    C2 = 0.03**2
    C3 = C2 / 2

    luminance = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)
    contrast = (2 * sigma1 * sigma2 + C2) / (sigma1_sq + sigma2_sq + C2)
    structure = (sigma12 + C3) / (sigma1 * sigma2 + C3)

    # Normal dssim would use this
    # dssim_map = (1 - luminance * contrast * structure) / 2
    # NeRF on the Go uses this:
    dssim_map = (1 - luminance) * (1 - contrast) * (1 - structure)
    dssim_map = rearrange(dssim_map, "(N B) C PH PW -> B C (N PH PW)", B=imgx.size(0))
    return dssim_map

    

class Loss(nn.Module):
    def __init__(self, hparams):
        super(Loss, self).__init__()
        self.hparams = hparams
        self.var_type = hparams["loss.var_type"]
        self.fine = hparams["nerf.N_importance"] > 0
        self.components = hparams["loss.components"]
        self.weights = "loss.weights."
        
        l_base_func = hparams["loss.base_func"]
        if l_base_func == "mse":
            self.l_base = MseLoss
        elif l_base_func == "cos":
            self.l_base = CosSimLoss
        else:
            raise NotImplementedError(f"Loss type {l_base_func} not implemented.")   


    def forward(self,inputs):
        if self.var_type == 'tar':
            variance = inputs["tar_var"]
        elif self.var_type == 'src':
            variance = inputs["src_var"]
        elif self.var_type == 'both':
            variance = inputs["var"]
        else:
            raise ValueError(f"Invalid var_type: {self.var_type}. Expected 'tar', 'src', or 'both'.")
        l_ret   = {}
        l_base  = self.l_base(inputs["tar_rgb"], inputs['render'])
        l_dssim = DSSIMLoss(inputs["tar_rgb"], inputs['render'], window_size=3)
        l_base_nll   = NLLLoss(l_base, variance)
        l_dssim_nll  = NLLLoss(l_dssim, variance)
        
        l_ret['base'] = l_base.mean()
        l_ret['dssim'] = l_dssim.mean()
        l_ret['base_nll'] = l_base_nll.mean()
        l_ret['dssim_nll'] = l_dssim_nll.mean()
            
        loss_all = 0.0
        for key in self.components:
            if key not in l_ret:
                raise ValueError(f"Loss key '{key}' not computed in forward pass.")
            loss_all += l_ret[key] * self.hparams[self.weights + key]
        
        l_ret['all'] = loss_all
        return l_ret
