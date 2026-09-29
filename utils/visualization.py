import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

DEFAULT_INVERSE_DEPTH_EPS = 1e-6
DEFAULT_HISTOGRAM_BINS = 64
DEFAULT_SENSITIVE_CMAP = "turbo"


def _tensor_to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _figure_to_pil(fig):
    canvas = FigureCanvas(fig)
    canvas.draw()
    width, height = canvas.get_width_height()
    image = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
    pil_image = Image.fromarray(image[..., :3])
    plt.close(fig)
    return pil_image


def _finite_range(values, percentiles=(1, 99)):
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0.0, 1.0

    min_value, max_value = np.percentile(finite_values, percentiles)
    if np.isclose(min_value, max_value):
        min_value = float(np.min(finite_values))
        max_value = float(np.max(finite_values))
    if np.isclose(min_value, max_value):
        max_value = min_value + 1.0
    return float(min_value), float(max_value)


def _to_scalar_map(value):
    array = _tensor_to_numpy(value).astype(np.float32)
    array = np.squeeze(array)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D scalar map, got shape {array.shape}")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def _to_uncertainty_norm(value, norm_type="l2"):
    array = _tensor_to_numpy(value).astype(np.float32)
    if array.ndim != 3:
        raise ValueError(f"Expected uncertainty map with shape (H, W, C), got {array.shape}")

    if norm_type == "l1":
        norm = np.sum(np.abs(array), axis=2)
    elif norm_type == "l2":
        norm = np.sqrt(np.sum(array**2, axis=2))
    else:
        raise ValueError(f"Unsupported norm type: {norm_type}")
    return np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0)


def _to_rgb_image(value, name):
    array = _tensor_to_numpy(value).astype(np.float32)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected {name} image with shape (H, W, 3), got {array.shape}")
    return array


def _masked_psnr(render, gt, mask):
    selected_error = (render[mask] - gt[mask]) ** 2
    mse = float(np.mean(selected_error))
    if mse == 0.0:
        return float("inf")
    return float(-10.0 * np.log10(max(mse, np.finfo(np.float32).tiny)))


def _lowest_value_mask(values, selected_ratio):
    flat_values = values.reshape(-1)
    selected_count = int(np.ceil(float(selected_ratio) * flat_values.size))
    selected_count = max(1, min(selected_count, flat_values.size))

    selected_indices = np.argpartition(flat_values, selected_count - 1)[:selected_count]
    mask = np.zeros(flat_values.shape, dtype=bool)
    mask[selected_indices] = True
    return mask.reshape(values.shape)


def _finite_psnr_values_for_plot(values):
    plot_values = np.asarray(values, dtype=np.float32)
    finite_values = plot_values[np.isfinite(plot_values)]
    if finite_values.size == 0:
        return np.full(plot_values.shape, 100.0, dtype=np.float32)

    finite_max = float(np.max(finite_values))
    finite_min = float(np.min(finite_values))
    replacement_margin = max(1.0, 0.1 * max(abs(finite_max - finite_min), 1.0))
    return np.nan_to_num(
        plot_values,
        nan=finite_min,
        posinf=finite_max + replacement_margin,
        neginf=finite_min - replacement_margin,
    )


def _select_thumbnail_thresholds(thresholds, max_count=3):
    candidate_thresholds = [float(threshold) for threshold in thresholds if float(threshold) < 1.0]
    preferred_thresholds_order = (0.8, 0.4, 0.2)
    preferred_thresholds = [
        threshold
        for threshold in preferred_thresholds_order
        if any(np.isclose(threshold, candidate) for candidate in candidate_thresholds)
    ]
    if len(preferred_thresholds) == len(preferred_thresholds_order):
        return preferred_thresholds

    if len(candidate_thresholds) <= max_count:
        return candidate_thresholds

    selected_indices = np.linspace(0, len(candidate_thresholds) - 1, max_count, dtype=int)
    return [candidate_thresholds[index] for index in selected_indices]


def _masked_render_thumbnail(render, src_var_norm, threshold):
    mask = _lowest_value_mask(src_var_norm, selected_ratio=threshold)
    thumbnail = np.ones_like(render, dtype=np.float32)
    thumbnail[mask] = np.clip(render[mask], 0.0, 1.0)
    return thumbnail


def _get_masked_render_thumbnails(thresholds, render, src_var, norm_type):
    if render is None or src_var is None:
        return []

    render_image = np.clip(_to_rgb_image(render, name="render"), 0.0, 1.0)
    src_var_norm = _to_uncertainty_norm(src_var, norm_type=norm_type)
    if src_var_norm.shape != render_image.shape[:2]:
        raise ValueError(f"Expected src_var spatial shape {render_image.shape[:2]}, got {src_var_norm.shape}")

    thumbnail_thresholds = _select_thumbnail_thresholds(thresholds)
    return [
        (threshold, _masked_render_thumbnail(render_image, src_var_norm, threshold))
        for threshold in thumbnail_thresholds
    ]


def _add_thumbnail_row(fig, gridspec, thumbnails):
    for index, (threshold, thumbnail) in enumerate(thumbnails):
        thumbnail_ax = fig.add_subplot(gridspec[1, index])
        thumbnail_ax.imshow(thumbnail)
        thumbnail_ax.set_title(f"threshold={threshold:.1f}", fontsize=9)
        thumbnail_ax.set_xticks([])
        thumbnail_ax.set_yticks([])
        for spine in thumbnail_ax.spines.values():
            spine.set_color("#d1d5db")
            spine.set_linewidth(0.8)


def _colorize_scalar_map(scalar_map, vmin, vmax, cmap):
    scale = max(vmax - vmin, np.finfo(np.float32).eps)
    normalized = np.clip((scalar_map - vmin) / scale, 0.0, 1.0)
    colormap = plt.get_cmap(cmap)
    image = colormap(normalized)[..., :3]
    return (image * 255.0).astype(np.uint8)


def _scalar_maps_range(scalar_maps):
    names = list(scalar_maps.keys())
    values = np.concatenate([scalar_maps[name].reshape(-1) for name in names])
    return _finite_range(values)


def compute_src_var_masked_psnr_curve(
    render,
    gt,
    src_var,
    thresholds=(1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
    norm_type="l2",
):
    thresholds = tuple(thresholds)
    if not thresholds:
        raise ValueError("Expected at least one src_var PSNR threshold.")
    if any(float(threshold) <= 0.0 or float(threshold) > 1.0 for threshold in thresholds):
        raise ValueError(f"Expected src_var PSNR thresholds in (0, 1], got {thresholds}.")

    render_image = _to_rgb_image(render, name="render")
    gt_image = _to_rgb_image(gt, name="gt")
    if render_image.shape != gt_image.shape:
        raise ValueError(
            f"Expected render and gt shapes to match, got {render_image.shape} and {gt_image.shape}"
        )

    src_var_norm = _to_uncertainty_norm(src_var, norm_type=norm_type)
    if src_var_norm.shape != render_image.shape[:2]:
        raise ValueError(f"Expected src_var spatial shape {render_image.shape[:2]}, got {src_var_norm.shape}")

    psnr_values = []
    selected_pixel_counts = []
    for threshold in thresholds:
        mask = _lowest_value_mask(src_var_norm, selected_ratio=threshold)
        psnr_values.append(_masked_psnr(render_image, gt_image, mask))
        selected_pixel_counts.append(int(mask.sum()))

    full_image_mask = np.ones(src_var_norm.shape, dtype=bool)
    return {
        "thresholds": [float(threshold) for threshold in thresholds],
        "psnr": psnr_values,
        "selected_pixel_counts": selected_pixel_counts,
        "full_psnr": _masked_psnr(render_image, gt_image, full_image_mask),
    }


def get_inverse_depth_img(depth, eps=DEFAULT_INVERSE_DEPTH_EPS, cmap=DEFAULT_SENSITIVE_CMAP):
    depth_map = _to_scalar_map(depth)
    inverse_depth = 1.0 / np.maximum(depth_map, eps)
    vmin, vmax = _finite_range(inverse_depth.reshape(-1))
    return _colorize_scalar_map(inverse_depth, vmin, vmax, cmap=cmap)


def get_uncertainty_images(var_maps, norm_type="l2", cmap=DEFAULT_SENSITIVE_CMAP):
    scalar_maps = {
        name: _to_uncertainty_norm(var_map, norm_type=norm_type)
        for name, var_map in var_maps.items()
    }
    vmin, vmax = _scalar_maps_range(scalar_maps)
    return [
        _colorize_scalar_map(scalar_map, vmin, vmax, cmap=cmap)
        for name, scalar_map in scalar_maps.items()
    ]


def get_uncertainty_histogram_images(var_maps, norm_type="l2", bins=DEFAULT_HISTOGRAM_BINS):
    scalar_maps = {
        name: _to_uncertainty_norm(var_map, norm_type=norm_type)
        for name, var_map in var_maps.items()
    }
    names = list(scalar_maps.keys())
    values = np.concatenate([scalar_maps[name].reshape(-1) for name in names])
    value_min, value_max = _finite_range(values)

    images = []
    for name in names:
        fig, ax = plt.subplots(figsize=(4, 3.2), dpi=120)
        finite_values = scalar_maps[name].reshape(-1)
        finite_values = finite_values[np.isfinite(finite_values)]
        ax.hist(finite_values, bins=bins, range=(value_min, value_max), color="#3b82f6")
        ax.set_title(name)
        ax.set_xlabel("pixel value")
        ax.set_ylabel("pixel count")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        images.append(_figure_to_pil(fig))
    return images


def get_src_var_masked_psnr_curve_image(curve, render=None, src_var=None, norm_type="l2"):
    thresholds = np.asarray(curve["thresholds"], dtype=np.float32)
    psnr_values = np.asarray(curve["psnr"], dtype=np.float32)
    plot_psnr_values = _finite_psnr_values_for_plot(psnr_values)
    full_psnr = _finite_psnr_values_for_plot([curve["full_psnr"]])[0]

    thumbnails = _get_masked_render_thumbnails(
        thresholds=thresholds,
        render=render,
        src_var=src_var,
        norm_type=norm_type,
    )
    if thumbnails:
        fig = plt.figure(figsize=(6.4, 5.0), dpi=120)
        gridspec = fig.add_gridspec(
            2,
            len(thumbnails),
            height_ratios=[3.2, 1.2],
            hspace=0.45,
        )
        ax = fig.add_subplot(gridspec[0, :])
        _add_thumbnail_row(fig, gridspec, thumbnails)
    else:
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)

    ax.plot(
        thresholds,
        plot_psnr_values,
        marker="o",
        linewidth=2,
        color="#2563eb",
        label="masked PSNR",
    )
    ax.axhline(
        y=full_psnr,
        color="#ef4444",
        linestyle="--",
        linewidth=1.5,
        label="full image PSNR",
    )
    ax.set_title("src-var masked PSNR")
    ax.set_xlabel("src-var lowest quantile")
    ax.set_ylabel("PSNR")
    ax.set_xlim(float(np.max(thresholds)), float(np.min(thresholds)))
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    if thumbnails:
        fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.08)
    else:
        fig.tight_layout()
    return _figure_to_pil(fig)
