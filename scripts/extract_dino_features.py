import argparse
import multiprocessing
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.config import DATASET_CONFIG_FILES, enabled_dataset_names, get_from_path, merge_from_file


# python scripts/extract_dino_features.py --dataset onthego --split all --device cuda:0 --batch-size 256
# python scripts/extract_dino_features.py --dataset robustnerf --split all --device cuda:0 --batch-size 256

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DINO_FEATURE_DIM = 384
DINO_PATCH_SIZE = 14


def parse_args():
    parser = argparse.ArgumentParser(description="Extract DINOv2 patch-token features for one configured dataset split.")
    parser.add_argument("--config", default=None, help="Optional YAML merged onto configs/default.yaml.")
    parser.add_argument("--dataset", required=True, choices=tuple(DATASET_CONFIG_FILES))
    parser.add_argument("--split", choices=("train", "test", "all"), default="all")
    parser.add_argument("--scene", action="append", help="Only extract these scene IDs; use DF3DV relative paths for DF3DV.")
    parser.add_argument("--batch-size", type=int, default=1)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--device", default=None)
    device_group.add_argument("--devices", nargs="+", help="One device per extraction worker, for example cuda:0 cuda:1.")
    return parser.parse_args()


def dino_input_size(height: int, width: int):
    resized_height = height // DINO_PATCH_SIZE * DINO_PATCH_SIZE
    resized_width = width // DINO_PATCH_SIZE * DINO_PATCH_SIZE
    if resized_height == 0 or resized_width == 0:
        raise ValueError(f"DINO input becomes empty for H={height}, W={width}.")
    return resized_height, resized_width


def save_feature(path: Path, feature: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
        np.save(temporary_file, feature)
    temporary_path.replace(path)


def load_dino_model(device):
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()


def ensure_scene_features(
    adapter,
    scene_path: str,
    input_height: int,
    input_width: int,
    batch_size: int,
    device=None,
    model=None,
):
    if batch_size <= 0:
        raise ValueError("DINO batch size must be positive.")
    records = list(adapter.iter_image_records(scene_path))
    if not records:
        raise ValueError(f"Scene has no frames: {scene_path}")
    feature_root = records[0][1].parent
    feature_root.mkdir(parents=True, exist_ok=True)
    resized_height, resized_width = dino_input_size(input_height, input_width)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        model = load_dino_model(resolved_device)
    transform = transforms.Compose([
        transforms.Resize((resized_height, resized_width), interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    with torch.inference_mode():
        for start in tqdm(range(0, len(records), batch_size), desc=f"DINO {scene_path}", leave=False):
            batch_items = records[start:start + batch_size]
            images = []
            for image_path, _ in batch_items:
                with Image.open(image_path) as image:
                    images.append(transform(image.convert("RGB"))[:3])
            tokens = model.forward_features(torch.stack(images).to(resolved_device))["x_norm_patchtokens"]
            features = tokens.reshape(
                len(batch_items),
                resized_height // DINO_PATCH_SIZE,
                resized_width // DINO_PATCH_SIZE,
                DINO_FEATURE_DIM,
            ).float().cpu().numpy()
            for (_, feature_path), feature in zip(batch_items, features):
                save_feature(feature_path, feature)
    return len(records), model


def scene_paths(adapter_or_config, config_or_split, split=None):
    from data.datasets.multi_scene import DF3DVAdapter

    if split is not None:
        adapter = adapter_or_config
        config = config_or_split
        split_names = ("train", "test") if split == "all" else (split,)
        paths = []
        for split_name in split_names:
            shards = tuple(config[f"dataset.scene_splits.{split_name}"])
            paths.extend(adapter.scene_paths(shards, nested_scene_dirs=split_name == "train"))
        return sorted(set(paths))

    config = adapter_or_config
    split = config_or_split
    split_names = ("train", "test") if split == "all" else (split,)
    paths = []
    for split_name in split_names:
        root = config[f"dataset.df3dv.roots.{split_name}"]
        adapter = DF3DVAdapter(root, config["dataset.picH"], config["dataset.picW"], config["dataset.df3dv.feature_root"])
        shards = tuple(config[f"dataset.df3dv.scene_splits.{split_name}"])
        paths.extend(
            (root, scene_path)
            for scene_path in adapter.scene_paths(shards, nested_scene_dirs=split_name == "train")
        )
    return sorted(set(paths))


class OntheGoAdapter:
    def __init__(self, root, feature_root):
        self.root = Path(root)
        self.feature_root = feature_root

    def iter_image_records(self, scene_path):
        scene_root = self.root / scene_path
        for image_path in sorted(path for path in (scene_root / "images").iterdir() if path.is_file()):
            yield image_path, scene_root / self.feature_root / f"{image_path.stem}.npy"


class RobustNeRFAdapter:
    def __init__(self, root, feature_root):
        self.root = Path(root)
        self.feature_root = feature_root

    def iter_image_records(self, scene_path):
        scene_root = self.root / scene_path
        for image_path in sorted(path for path in (scene_root / "images").iterdir() if path.is_file()):
            yield image_path, scene_root / self.feature_root / f"{image_path.stem}.npy"


def dataset_scene_specs(config, dataset_name, split, selected_scenes=None):
    from data.datasets.multi_scene import DF3DVAdapter

    split_names = ("train", "test") if split == "all" else (split,)
    specs = []
    for split_name in split_names:
        prefix = f"dataset.{dataset_name}"
        if dataset_name == "df3dv":
            root = config[f"{prefix}.roots.{split_name}"]
            adapter = DF3DVAdapter(root, config["dataset.picH"], config["dataset.picW"], config[f"{prefix}.feature_root"])
            scene_ids = tuple(selected_scenes or config[f"{prefix}.scene_splits.{split_name}"])
            scene_paths_for_split = adapter.scene_paths(
                scene_ids, nested_scene_dirs=split_name == "train"
            )
        else:
            root = config[f"{prefix}.root"]
            scene_paths_for_split = selected_scenes or config[f"{prefix}.scene_splits.{split_name}"]
        specs.extend((dataset_name, root, config[f"{prefix}.feature_root"], scene_path) for scene_path in scene_paths_for_split)
    return sorted(set(specs))


def _create_adapter(dataset_name, root, feature_root, pic_height, pic_width):
    from data.datasets.multi_scene import DF3DVAdapter

    if dataset_name == "df3dv":
        return DF3DVAdapter(root, pic_height, pic_width, feature_root)
    if dataset_name == "onthego":
        return OntheGoAdapter(root, feature_root)
    if dataset_name == "robustnerf":
        return RobustNeRFAdapter(root, feature_root)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def extract_scene_group(pic_height, pic_width, scene_specs, batch_size, device):
    extracted = 0
    model = None
    adapters = {}
    for dataset_name, root, feature_root, scene_path in scene_specs:
        adapter_key = (dataset_name, root, feature_root)
        adapter = adapters.setdefault(adapter_key, _create_adapter(dataset_name, root, feature_root, pic_height, pic_width))
        scene_extracted, model = ensure_scene_features(
            adapter,
            scene_path,
            pic_height,
            pic_width,
            batch_size,
            device,
            model=model,
        )
        extracted += scene_extracted
    print(f"[{device}] Extracted {extracted} DINO feature file(s).")


def main():
    args = parse_args()
    config = get_from_path(args.config)
    if args.dataset not in enabled_dataset_names(config):
        config_file = Path(__file__).resolve().parents[1] / "configs" / DATASET_CONFIG_FILES[args.dataset]
        merge_from_file(config, str(config_file))

    pic_height = config["dataset.picH"]
    pic_width = config["dataset.picW"]
    selected_scenes = dataset_scene_specs(config, args.dataset, args.split, args.scene)
    batch_size = args.batch_size
    devices = args.devices or [args.device or ("cuda" if torch.cuda.is_available() else "cpu")]

    if len(devices) == 1:
        extract_scene_group(pic_height, pic_width, selected_scenes, batch_size, devices[0])
        return

    context = multiprocessing.get_context("spawn")
    workers = []
    for index, device in enumerate(devices):
        assigned_scenes = selected_scenes[index::len(devices)]
        if not assigned_scenes:
            continue
        worker = context.Process(
            target=extract_scene_group,
            args=(pic_height, pic_width, assigned_scenes, batch_size, device),
        )
        worker.start()
        workers.append(worker)
    for worker in workers:
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"DINO feature extraction worker exited with code {worker.exitcode}.")


if __name__ == "__main__":
    main()
