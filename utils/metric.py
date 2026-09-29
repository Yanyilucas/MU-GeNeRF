import lpips
import torch
from kornia.losses import ssim as dssim


lpips_alex = None


def _get_lpips_alex(device: torch.device):
    global lpips_alex
    if lpips_alex is None:
        lpips_alex = lpips.LPIPS(net="alex").to(device)
    elif next(lpips_alex.parameters()).device != device:
        lpips_alex = lpips_alex.to(device)
    return lpips_alex


def mse(image_pred, image_gt, valid_mask=None, reduction="mean"):
    value = (image_pred - image_gt) ** 2
    if valid_mask is not None:
        value = value[valid_mask]
    if reduction == "mean":
        return torch.mean(value)
    return value


def psnr(image_pred, image_gt, valid_mask=None, reduction="mean"):
    return -10 * torch.log10(mse(image_pred, image_gt, valid_mask, reduction))


def ssim(image_pred, image_gt, reduction="mean"):
    """
    image_pred and image_gt: (1, 3, H, W)
    """
    dssim_ = dssim.ssim_loss(
        image_pred, image_gt, 3, reduction=reduction
    )  # dissimilarity in [0, 1]
    return 1 - 2 * dssim_  # in [-1, 1]



def eval_image_metrics(gt: torch.Tensor, render: torch.Tensor) -> dict:
    """
    Evaluate PSNR, SSIM, LPIPS between two images using existing tools.
    
    Args:
        gt (torch.Tensor): Ground truth image, shape (H, W, 3), float in [0, 1], on CUDA.
        render (torch.Tensor): Rendered image, same shape and dtype as gt.

    Returns:
        dict: {
            'psnr': float,
            'ssim': float,
            'lpips': float
        }
    """
    assert gt.shape == render.shape and gt.shape[-1] == 3 and gt.ndim == 3
    assert gt.is_cuda and render.is_cuda
    assert gt.dtype == torch.float32
    lpips_alex = _get_lpips_alex(gt.device)

    # --- Convert to (1, 3, H, W) for SSIM and LPIPS ---
    gt_ = gt.permute(2, 0, 1).unsqueeze(0)       # (1, 3, H, W)
    render_ = render.permute(2, 0, 1).unsqueeze(0)

    # --- PSNR ---
    psnr_val = psnr(render, gt)

    # --- SSIM ---
    ssim_val = ssim(render_, gt_)  # return value in [-1, 1]

    # --- LPIPS ---
    gt_lpips = gt_ * 2 - 1         # [0,1] → [-1,1]
    render_lpips = render_ * 2 - 1
    lpips_val = lpips_alex(gt_lpips, render_lpips).item()

    return {
        'psnr': psnr_val.item(),
        'ssim': ssim_val.item(),
        'lpips': lpips_val
    }
    
if __name__ == "__main__":
    import torch

    # Randomly generate two H x W x 3 images.
    H, W = 256, 256
    img1 = torch.rand(H, W, 3, device="cuda")  # Ground truth
    img2 = torch.rand(H, W, 3, device="cuda")  # Prediction / Render

    # Call evaluation function.
    metrics = eval_image_metrics(img1, img2)

    # Print results.
    print("Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k.upper()}: {v:.4f}")
