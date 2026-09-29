import torch
from kornia.geometry import create_meshgrid
import torch.nn.functional as F
from einops import rearrange, reduce, repeat

def get_ray_directions_RUB(H, W, K):
    """
    Get ray directions for all pixels in camera coordinate.
    Reference: https://www.scratchapixel.com/lessons/3d-basic-rendering/
               ray-tracing-generating-camera-rays/standard-coordinate-systems

    Inputs:
        H, W: image height and width
        K: (3, 3) camera intrinsics

    Outputs:
        directions: (H, W, 3), the direction of the rays in camera coordinate
    """
    grid = create_meshgrid(H, W, normalized_coordinates=False)[0]
    i, j = grid.unbind(-1)
    # the direction here is without +0.5 pixel centering as calibration is not so accurate
    # see https://github.com/bmild/nerf/issues/24
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    directions = torch.stack(
        [(i - cx) / fx, -(j - cy) / fy, -torch.ones_like(i)], -1
    )  # (H, W, 3)  #@ RUB coordinate system

    # directions = torch.stack(
    #     [(i - cx) / fx, (j - cy) / fy, torch.ones_like(i)], -1
    # )  # (H, W, 3)  #@ RDF coordinate system

    return directions


def get_ray_directions_RDF(H, W, K):
    """
    Get ray directions for all pixels in camera coordinate.
    Reference: https://www.scratchapixel.com/lessons/3d-basic-rendering/
               ray-tracing-generating-camera-rays/standard-coordinate-systems

    Inputs:
        H, W: image height and width
        K: (3, 3) camera intrinsics

    Outputs:
        directions: (H, W, 3), the direction of the rays in camera coordinate
    """
    grid = create_meshgrid(H, W, normalized_coordinates=False)[0]
    i, j = grid.unbind(-1)
    # the direction here is without +0.5 pixel centering as calibration is not so accurate
    # see https://github.com/bmild/nerf/issues/24
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # directions = torch.stack(
    #     [(i - cx) / fx, -(j - cy) / fy, -torch.ones_like(i)], -1
    # )  # (H, W, 3)  #@ RUB coordinate system

    directions = torch.stack(
        [(i - cx) / fx, (j - cy) / fy, torch.ones_like(i)], -1
    )  # (H, W, 3)  #@ RDF coordinate system

    return directions


def get_batch_rays(directions, c2w):
    """
    Compute ray origins and normalized directions for batch images (world frame).

    Reference:
        https://www.scratchapixel.com/lessons/3d-basic-rendering/
        ray-tracing-generating-camera-rays/standard-coordinate-systems

    Inputs:
        directions: (B, chunk, 3) precomputed ray directions in camera frame
        c2w: (B, 3, 4) transform from camera frame to world frame

    Outputs:
        rays_o: (B, chunk, 3) ray origins in world frame
        rays_d: (B, chunk, 3) normalized ray directions in world frame
    """
    # Ensure input shapes are valid.
    assert (
        directions.dim() == 3 and directions.size(-1) == 3
    ), "directions must have shape (B, chunk, 3)"
    assert (
        c2w.dim() == 3 and c2w.size(1) == 3 and c2w.size(2) == 4
    ), "c2w must have shape (B, 3, 4)"
    assert directions.size(0) == c2w.size(0), "Batch dimension B must match"

    # Split rotation and translation.
    R = c2w[:, :, :3]  # (B, 3, 3)
    T = c2w[:, :, 3]  # (B, 3)

    # Rotate ray directions: (B, chunk, 3) x (B, 3, 3)^T -> (B, chunk, 3)

    rays_d = torch.matmul(directions, R.transpose(1, 2))  # (B, chunk, 3)

    # Normalize ray directions.
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)  # (B, chunk, 3)

    # Ray origins are camera positions: (B, 1, 3) -> (B, chunk, 3)
    rays_o = T.unsqueeze(1).expand(rays_d.shape)  # (B, chunk, 3)

    return rays_o, rays_d


def get_rays(directions, c2w):
    """
    Get ray origin and normalized directions in world coordinate for all pixels in one image.
    Reference: https://www.scratchapixel.com/lessons/3d-basic-rendering/
               ray-tracing-generating-camera-rays/standard-coordinate-systems

    Inputs:
        directions: (H, W, 3) precomputed ray directions in camera coordinate
        c2w: (3, 4) transformation matrix from camera coordinate to world coordinate

    Outputs:
        rays_o: (H*W, 3), the origin of the rays in world coordinate
        rays_d: (H*W, 3), the normalized direction of the rays in world coordinate
    """
    if (
        len(c2w.shape) == 3
        and len(directions.shape) == 2
        and c2w.size(0) == directions.size(0)
    ):
        rays_d = torch.matmul(directions[:, None, :], c2w[:, :, :3].permute(0, 2, 1))[
            :, 0, :
        ]
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        rays_o = c2w[..., 3]

        rays_d = rays_d.view(-1, 3)
        rays_o = rays_o.view(-1, 3)
    else:
        # Rotate ray directions from camera coordinate to the world coordinate
        rays_d = directions @ c2w[:, :3].T  # (H, W, 3)
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        # The origin of all rays is the camera origin in world coordinate
        rays_o = c2w[:, 3].expand(rays_d.shape)  # (H, W, 3)

        rays_d = rays_d.view(-1, 3)
        rays_o = rays_o.view(-1, 3)

    return rays_o, rays_d


def get_ndc_rays(H, W, focal, near, rays_o, rays_d):
    """
    Transform rays from world coordinate to NDC.
    NDC: Space such that the canvas is a cube with sides [-1, 1] in each axis.
    For detailed derivation, please see:
    http://www.songho.ca/opengl/gl_projectionmatrix.html
    https://github.com/bmild/nerf/files/4451808/ndc_derivation.pdf

    In practice, use NDC "if and only if" the scene is unbounded (has a large depth).
    See https://github.com/bmild/nerf/issues/18

    Inputs:
        H, W, focal: image height, width and focal length
        near: (N_rays) or float, the depths of the near plane
        rays_o: (N_rays, 3), the origin of the rays in world coordinate
        rays_d: (N_rays, 3), the direction of the rays in world coordinate

    Outputs:
        rays_o: (N_rays, 3), the origin of the rays in NDC
        rays_d: (N_rays, 3), the direction of the rays in NDC
    """
    # Shift ray origins to near plane
    t = -(near + rays_o[..., 2]) / rays_d[..., 2]
    rays_o = rays_o + t[..., None] * rays_d

    # Store some intermediate homogeneous results
    ox_oz = rays_o[..., 0] / rays_o[..., 2]
    oy_oz = rays_o[..., 1] / rays_o[..., 2]

    # Projection
    o0 = -1.0 / (W / (2.0 * focal)) * ox_oz
    o1 = -1.0 / (H / (2.0 * focal)) * oy_oz
    o2 = 1.0 + 2.0 * near / rays_o[..., 2]

    d0 = -1.0 / (W / (2.0 * focal)) * (rays_d[..., 0] / rays_d[..., 2] - ox_oz)
    d1 = -1.0 / (H / (2.0 * focal)) * (rays_d[..., 1] / rays_d[..., 2] - oy_oz)
    d2 = 1 - o2

    rays_o = torch.stack([o0, o1, o2], -1)  # (B, 3)
    rays_d = torch.stack([d0, d1, d2], -1)  # (B, 3)

    return rays_o, rays_d


def idxImg2feat_grid_sample(ray_idx, H, W, tar_feat):
    """
    Map ray indices to feature-map coordinates and sample features with bilinear interpolation.
    This function uses PyTorch grid_sample for efficiency.

    Args:
    - ray_idx: Tensor of shape (B, RN), long type, ray indices on RGB image in [0, H*W-1]
    - H: int, original image height
    - W: int, original image width
    - tar_feat: Tensor of shape (B, C, Hf, Wf), feature map
    - scale: int, scale factor such that Hf = H // scale, Wf = W // scale

    Returns:
    - selected_feats: Tensor of shape (B, RN, C), sampled features
    """
    B, RN = ray_idx.shape
    C, Hf, Wf = tar_feat.shape[1], tar_feat.shape[2], tar_feat.shape[3]

    device = tar_feat.device  # Keep all tensors on the same device.

    # Convert linear indices to 2D coordinates (i, j) using torch.div.
    i = torch.div(ray_idx, W, rounding_mode="floor")  # row coordinates, shape (B, RN)
    j = ray_idx % W  # column coordinates, shape (B, RN)

    grid_y = (i.float() / (H - 1)) * 2 - 1  # (B, RN)
    grid_x = (j.float() / (W - 1)) * 2 - 1  # (B, RN)

    # Build sampling grid with shape (B, RN, 1, 2).
    grid = torch.stack((grid_x, grid_y), dim=-1)  # (B, RN, 2)
    grid = grid.unsqueeze(2)  # (B, RN, 1, 2)

    # Sample with grid_sample.
    sampled_feats = F.grid_sample(
        tar_feat, grid, mode="bilinear", padding_mode="border", align_corners=True
    )  # (B, C, RN, 1)

    # Reshape output to (B, RN, C).
    sampled_feats = sampled_feats.squeeze(-1).permute(0, 2, 1)  # (B, RN, C)

    return sampled_feats


def sample_ray_idx(batch_size, H, W, N_rays, device="cuda"):
    """color patch sample

    Args:
        batch_size:
        H :
        W :
        N_rays:
    Returns:
       ray_idx: (B, N_rays), sampled pixel indices.
       Each core index expands to a 3x3 patch with local order
       [(-1,-1), (-1,0), (-1,1), (0,-1), (0,0), (0,1), (1,-1), (1,0), (1,1)].
    """
    assert N_rays % 9 == 0, "N_rays must be a multiple of 9"
    dy_offsets = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=device)
    dx_offsets = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=device)
    core_N_rays = N_rays // 9
    ys = torch.arange(1, H - 1, device=device)
    xs = torch.arange(1, W - 1, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    valid_indices = (grid_y * W + grid_x).reshape(-1)
    core_ray_idx = torch.argsort(torch.rand(batch_size, len(valid_indices)), dim=-1)[
        :, :core_N_rays
    ]
    core_pixels = valid_indices[core_ray_idx]
    core_y = torch.div(core_pixels, W, rounding_mode="floor")
    core_x = core_pixels % W
    final_y = core_y.unsqueeze(-1) + dy_offsets
    final_x = core_x.unsqueeze(-1) + dx_offsets
    return (final_y * W + final_x).reshape(batch_size, -1)


def sample_tar_var_with_grid(tar_var, ray_idx, orig_size,f_scale=1):
    """
    Sample features from tar_var using grid_sample based on ray_idx (1D indices on original image).

    Args:
        tar_var: Tensor [B, H', W', C], feature map (H'=H//4, W'=W//4)
        ray_idx: Tensor [B, Chunk], 1D pixel indices on original image in [0, H*W)
        orig_H: original image height
        orig_W: original image width

    Returns:
        Tensor [B, Chunk, C], sampled features
    """
    orig_H, orig_W = orig_size
    B, _, C = tar_var.shape
    H_ = orig_H // f_scale
    W_ = orig_W // f_scale
    assert tar_var.shape[1] == H_ * W_, "tar_var shape mismatch"
    tar_var = tar_var.view(B, H_, W_, C)  # [B, H', W', C]

    # Convert flattened ray_idx to (y, x) coordinates.
    y = torch.div(ray_idx, orig_W, rounding_mode="floor")  # [B, Chunk]

    x = ray_idx % orig_W   # [B, Chunk]

    # Map to feature-map coordinates and normalize to [-1, 1].
    y = y.float() / (orig_H - 1) * 2 - 1  # [B, Chunk]
    x = x.float() / (orig_W - 1) * 2 - 1  # [B, Chunk]

    # Build grid. Note grid_sample expects (x, y) ordering.
    grid = torch.stack([x, y], dim=-1)  # [B, Chunk, 2]
    grid = grid.unsqueeze(2)           # [B, Chunk, 1, 2]

    # Permute tar_var to grid_sample format [B, C, H', W'].
    tar_var = tar_var.permute(0, 3, 1, 2)  # [B, C, H', W']

    # Sample.
    sampled = F.grid_sample(tar_var, grid, mode='bilinear', align_corners=True)  # [B, C, Chunk, 1]

    # Reshape to [B, Chunk, C].
    sampled = sampled.squeeze(-1).permute(0, 2, 1)
    return sampled


def sample_pdf(bins, weights, N_importance, det=False, eps=1e-5):
    """
    Sample @N_importance samples from @bins with distribution defined by @weights.
    Inputs:
        bins: (N_rays, N_samples_+1) where N_samples_ is "the number of coarse samples per ray - 2"
        weights: (N_rays, N_samples_)
        N_importance: the number of samples to draw from the distribution
        det: deterministic or not
        eps: a small number to prevent division by zero
    Outputs:
        samples: the sampled samples
    """
    B, N_rays, N_samples_ = weights.shape
    weights = weights + eps  # prevent division by zero (don't do inplace op!)
    pdf = weights / reduce(weights, "B n1 n2 ->B n1 1", "sum")  # (B N_rays, N_samples_)
    cdf = torch.cumsum(
        pdf, -1
    )  # (B,N_rays, N_samples), cumulative distribution function
    cdf = torch.cat(
        [torch.zeros_like(cdf[:, :, :1]), cdf], -1
    )  # (B N_rays, N_samples_+1)
    # padded to 0~1 inclusive
    if det:
        u = torch.linspace(0, 1, N_importance, device=bins.device)
        u = u.expand(B, N_rays, N_importance)
    else:
        u = torch.rand(B, N_rays, N_importance, device=bins.device)
    u = u.contiguous()

    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp_min(inds - 1, 0)
    above = torch.clamp_max(inds, N_samples_)

    inds_sampled = rearrange(
        torch.stack([below, above], -1), "B n1 n2 c ->B n1 (n2 c)", c=2
    )
    # //__import__('ipdb').set_trace()
    cdf_g = rearrange(
        torch.gather(cdf, -1, inds_sampled), "B n1 (n2 c) ->B n1 n2 c", c=2
    )
    bins_g = rearrange(
        torch.gather(bins, -1, inds_sampled), "B n1 (n2 c) ->B n1 n2 c", c=2
    )

    denom = cdf_g[..., 1] - cdf_g[..., 0]
    # denom equals 0 means a bin has weight 0, in which case it will not be sampled
    denom[denom < eps] = 1
    # anyway, therefore any value for it is fine (set to 1 here)

    samples = bins_g[..., 0] + (u - cdf_g[..., 0]) / denom * (
        bins_g[..., 1] - bins_g[..., 0]
    )
    return samples


if __name__ == "__main__":
    batch_size = 2
    H, W = 320, 640  # Image size
    N_rays = 1024 // 9 * 9  # Must be a multiple of 9 (3x3 patch)
    device = "cpu"
    print("\n=== 3x3 patch mode ===")
    ray_idx_patch_1 = sample_ray_idx(
        batch_size=batch_size, H=H, W=W, N_rays=N_rays, device=device
    )
    ray_idx_patch_1 = ray_idx_patch_1.view(batch_size, -1, 3, 3)
    core_ray_idx = ray_idx_patch_1[:, :, 1, 1]
    print("Sampled ray_idx shape:", ray_idx_patch_1.shape)  # should be (batch_size, N_rays)
    print("Sampled ray_idx:", ray_idx_patch_1)
    print("core_ray_idx:", core_ray_idx)
