from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import json

import numpy as np
import torch
from einops import repeat
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import utils.camera as camera
import utils.ray as ray
from utils.colmap import read_points3d_xyz_binary
from utils.logger import Logger as cLog


@dataclass(frozen=True)
class FrameRecord:
    image_id: str
    image_path: Path
    feature_path: Path
    c2w: np.ndarray


@dataclass
class SceneMetadata:
    scene_id: str
    frames: Dict[str, FrameRecord]
    train_ids: List[str]
    test_ids: List[str]
    K: np.ndarray
    directions: torch.Tensor
    ray_bounds: Dict[str, torch.Tensor]


def _angular_distances(target_rotation: np.ndarray, source_rotations: np.ndarray) -> np.ndarray:
    relative_rotation = source_rotations.transpose(0, 2, 1) @ target_rotation
    trace = np.trace(relative_rotation, axis1=1, axis2=2)
    return np.arccos(np.clip((trace - 1.0) / 2.0, -1.0 + 1e-6, 1.0 - 1e-6))


class DF3DVAdapter:
    def __init__(self, root: str, pic_height: int, pic_width: int, feature_root: str = "dino_feature", far: float = 5.0):
        self.root = Path(root)
        self.pic_height = pic_height
        self.pic_width = pic_width
        self.feature_root = feature_root
        self.far = far

    def scene_paths(self, scene_ids: Tuple[str, ...], nested_scene_dirs: bool) -> Iterable[str]:
        scene_roots = (
            sorted(path for path in self.root.iterdir() if path.is_dir())
            if scene_ids == ("all",)
            else [self.root / scene_id for scene_id in scene_ids]
        )
        if not nested_scene_dirs:
            for scene_root in scene_roots:
                if not scene_root.is_dir():
                    raise FileNotFoundError(f"DF3DV scene does not exist: {scene_root}")
                yield scene_root.relative_to(self.root).as_posix()
            return

        for scene_group in scene_roots:
            if not scene_group.is_dir():
                raise FileNotFoundError(f"DF3DV scene group does not exist: {scene_group}")
            for scene_root in sorted(path for path in scene_group.iterdir() if path.is_dir()):
                yield scene_root.relative_to(self.root).as_posix()

    def load_scene(self, relative_path: str) -> SceneMetadata:
        scene_root = self.root / relative_path
        all_root = self._all_root(scene_root)
        transforms_path = all_root / "transforms.json"
        split_path = all_root / "split.json"
        points_path = all_root / "sparse" / "0" / "points3D.bin"
        for path in (transforms_path, split_path, points_path):
            if not path.is_file():
                raise FileNotFoundError(f"DF3DV scene '{relative_path}' is missing {path}")

        transforms_data = json.loads(transforms_path.read_text())
        train_ids, test_ids = self.read_split(relative_path)
        frame_data = {Path(frame["file_path"]).name: frame for frame in transforms_data.get("frames", [])}
        frame_ids = train_ids + test_ids
        missing = sorted(set(frame_ids) - set(frame_data))
        if missing:
            raise ValueError(f"Frames from {split_path} are absent from transforms.json: {missing[:3]}")

        original_width = float(transforms_data["w"])
        original_height = float(transforms_data["h"])
        K = np.array(
            [[transforms_data["fl_x"], 0.0, transforms_data.get("cx", original_width / 2)],
             [0.0, transforms_data["fl_y"], transforms_data.get("cy", original_height / 2)],
             [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        K[0, [0, 2]] *= self.pic_width / original_width
        K[1, [1, 2]] *= self.pic_height / original_height

        poses = np.stack([np.asarray(frame_data[frame_id]["transform_matrix"], dtype=np.float32) for frame_id in frame_ids])
        poses, world_transform = camera.transform_poses_pca(poses)
        directions = ray.get_ray_directions_RUB(self.pic_height, self.pic_width, K).view(-1, 3)
        ray_bounds = self._build_ray_info(poses, frame_ids, points_path, directions, world_transform)
        feature_root = scene_root / self.feature_root
        frames = {
            frame_id: FrameRecord(
                image_id=frame_id,
                image_path=all_root / "undistortion_images" / frame_id,
                feature_path=feature_root / f"{Path(frame_id).stem}.npy",
                c2w=pose.astype(np.float32),
            )
            for frame_id, pose in zip(frame_ids, poses)
        }
        for frame in frames.values():
            if not frame.image_path.is_file():
                raise FileNotFoundError(f"DF3DV image does not exist: {frame.image_path}")
        return SceneMetadata(relative_path, frames, train_ids, test_ids, K, directions, ray_bounds)

    def read_split(self, relative_path: str) -> Tuple[List[str], List[str]]:
        split_path = self._all_root(self.root / relative_path) / "split.json"
        if not split_path.is_file():
            raise FileNotFoundError(f"DF3DV scene '{relative_path}' is missing {split_path}")
        split_data = json.loads(split_path.read_text())
        if set(split_data) != {"train", "test"}:
            raise ValueError(f"DF3DV split.json must contain train/test: {split_path}")
        train_ids, test_ids = list(split_data["train"]), list(split_data["test"])
        if len(train_ids) + len(test_ids) != len(set(train_ids + test_ids)):
            raise ValueError(f"Duplicated frame id in {split_path}")
        return train_ids, test_ids

    def iter_image_records(self, relative_path: str) -> Iterable[Tuple[Path, Path]]:
        scene_root = self.root / relative_path
        all_root = self._all_root(scene_root)
        train_ids, test_ids = self.read_split(relative_path)
        for frame_id in train_ids + test_ids:
            image_path = all_root / "undistortion_images" / frame_id
            if not image_path.is_file():
                raise FileNotFoundError(f"DF3DV image does not exist: {image_path}")
            yield image_path, scene_root / self.feature_root / f"{Path(frame_id).stem}.npy"

    def _all_root(self, scene_root: Path) -> Path:
        return scene_root / f"{scene_root.name}-All"

    def _build_ray_info(self, poses, frame_ids, points_path, directions, world_transform):
        xyz = read_points3d_xyz_binary(str(points_path))
        if len(xyz) == 0:
            raise ValueError(f"COLMAP point cloud is empty: {points_path}")
        homogeneous_xyz = np.concatenate([xyz, np.ones((len(xyz), 1), dtype=np.float32)], axis=1)
        homogeneous_xyz = homogeneous_xyz @ world_transform.T
        camera_fars, bounds = [], {}
        for frame_id, pose in zip(frame_ids, poses):
            c2w = np.vstack([pose, np.array([0, 0, 0, 1], dtype=np.float32)])
            camera_xyz = (homogeneous_xyz @ np.linalg.inv(c2w).T)[:, :3]
            depths = -camera_xyz[camera_xyz[:, 2] < 0, 2]
            if len(depths) < 10:
                bounds[frame_id] = None
                continue
            bounds[frame_id] = (np.percentile(depths, 0.1), np.percentile(depths, 99.9))
            camera_fars.append(bounds[frame_id][1])
        if not camera_fars:
            raise ValueError(f"No valid COLMAP depth bounds in {points_path}")
        far_max = float(np.max(camera_fars))
        scale = far_max / self.far
        poses /= scale
        result = {}
        for frame_id in frame_ids:
            near, far = bounds[frame_id] or (max(0.1, far_max * 0.001), far_max)
            result[frame_id] = torch.tensor(
                [near / scale * 0.75, far / scale * 1.5],
                dtype=directions.dtype,
            )
        return result


class DF3DVDataset(Dataset):
    def __init__(self, hparams, split="train"):
        self.hparams = hparams
        self.split = split
        self.pic_height = hparams["dataset.picH"]
        self.pic_width = hparams["dataset.picW"]
        self.num_src = hparams["dataset.num_src"] if split == "train" else hparams["dataset.num_src_test"]
        self.num_src_in_trainset = self.num_src if split == "train" else hparams["dataset.num_src_test_in_trainset"]
        if not 0 <= self.num_src_in_trainset <= self.num_src:
            raise ValueError(
                "dataset.num_src_test_in_trainset must be between 0 and dataset.num_src_test."
            )
        self.pose_utils = camera.Pose()
        self.transform = transforms.ToTensor()
        self.root = hparams[f"dataset.df3dv.roots.{split}"]
        self.adapter = DF3DVAdapter(
            self.root, self.pic_height, self.pic_width, hparams["dataset.df3dv.feature_root"]
        )
        self.scenes: List[str] = []
        self.metadata: Dict[str, SceneMetadata] = {}
        self.scene_train_ids: Dict[str, List[str]] = {}
        self.global_idx2scene_idx: List[Tuple[str, int]] = []
        self.scene_img_ids_split: Dict[str, List[str]] = {}
        self._load_scenes()
        self.N_images = len(self.global_idx2scene_idx)
        self.N_images_train = sum(len(train_ids) for train_ids in self.scene_train_ids.values())

    def _load_scenes(self):
        scene_ids = tuple(self.hparams[f"dataset.df3dv.scene_splits.{self.split}"])
        if not scene_ids:
            raise ValueError(f"dataset.df3dv.scene_splits.{self.split} must contain at least one scene.")
        skipped_scenes = []
        for scene_path in self.adapter.scene_paths(scene_ids, nested_scene_dirs=self.split == "train"):
            train_ids, test_ids = self.adapter.read_split(scene_path)
            target_ids = train_ids if self.split == "train" else test_ids
            if not target_ids:
                raise ValueError(f"Scene has no target frames for split '{self.split}': {scene_path}")
            if not self._has_enough_source_frames(train_ids, test_ids):
                skipped_scenes.append(scene_path)
                continue
            self.scenes.append(scene_path)
            self.scene_train_ids[scene_path] = train_ids
            self.scene_img_ids_split[scene_path] = target_ids
            self.global_idx2scene_idx.extend((scene_path, index) for index in range(len(target_ids)))
        if not self.scenes:
            raise ValueError(f"No valid DF3DV scenes found in: {scene_ids}")
        if skipped_scenes:
            cLog.warning(
                f"Skip {len(skipped_scenes)} DF3DV scene(s) in split '{self.split}' without enough source frames."
            )

    def _has_enough_source_frames(self, train_ids, test_ids):
        if self.split == "train":
            return len(train_ids) > self.num_src
        num_src_in_testset = self.num_src - self.num_src_in_trainset
        return len(train_ids) >= self.num_src_in_trainset and len(test_ids) - 1 >= num_src_in_testset

    def __len__(self):
        return self.N_images

    def __getitem__(self, index):
        scene_id, target_index = self.global_idx2scene_idx[index]
        metadata = self._get_metadata(scene_id)
        target_id = self.scene_img_ids_split[scene_id][target_index]
        source_ids = self._sample_sources(metadata, target_id)
        target = self._load_frame(metadata, target_id, load_feature=True)
        sources = [self._load_frame(metadata, source_id, load_feature=False) for source_id in source_ids]
        source_c2w = torch.stack([frame["c2w"] for frame in sources])
        K = torch.tensor(metadata.K, dtype=torch.float32)
        return {
            "scene": scene_id,
            "tar": {"rgb": target["rgb"], "dino": target["dino"],
                    "ray_info": metadata.ray_bounds[target_id].expand(len(metadata.directions), -1),
                    "direction": metadata.directions, "c2w": target["c2w"], "w2c": self.pose_utils.invert(target["c2w"]),
                    "Ks": K, "id_": target_id, "idx": target_index},
            "src": {"rgb": torch.stack([frame["rgb"] for frame in sources]), "c2w": source_c2w,
                    "w2c": self.pose_utils.invert(source_c2w),
                    "ray_info": torch.cat([metadata.ray_bounds[source_id].expand(len(metadata.directions), -1) for source_id in source_ids]),
                    "direction": repeat(metadata.directions, "hw c -> views hw c", views=self.num_src),
                    "Ks": repeat(K, "x y -> views x y", views=self.num_src), "id_": source_ids,
                    "idx": torch.tensor([(metadata.train_ids + metadata.test_ids).index(source_id) for source_id in source_ids])},
        }

    def _get_metadata(self, scene_id: str) -> SceneMetadata:
        if scene_id not in self.metadata:
            self.metadata[scene_id] = self.adapter.load_scene(scene_id)
        return self.metadata[scene_id]

    def _load_frame(self, metadata, frame_id, load_feature):
        record = metadata.frames[frame_id]
        with Image.open(record.image_path) as image:
            image = image.convert("RGB").resize((self.pic_width, self.pic_height), Image.LANCZOS)
        result = {
            "rgb": self.transform(image).view(3, -1).permute(1, 0),
            "c2w": torch.tensor(record.c2w, dtype=torch.float32),
        }
        if load_feature:
            if not record.feature_path.is_file():
                raise FileNotFoundError(
                    f"Missing DINO feature: {record.feature_path}. Extract features before training with "
                    "`python scripts/extract_dino_features.py --dataset df3dv --split all --device cuda`."
                )
            feature = np.load(record.feature_path)
            result["dino"] = torch.tensor(feature, dtype=torch.float32)
        return result

    def _sample_sources(self, metadata, target_id):
        if self.split == "train":
            source_groups = [
                ([frame_id for frame_id in metadata.train_ids if frame_id != target_id], self.num_src),
            ]
        else:
            source_groups = [
                (metadata.train_ids, self.num_src_in_trainset),
                ([frame_id for frame_id in metadata.test_ids if frame_id != target_id], self.num_src - self.num_src_in_trainset),
            ]
        source_ids = []
        for candidates, count in source_groups:
            if count == 0:
                continue
            source_ids.extend(self._select_sources(metadata, target_id, candidates, count))
        return source_ids

    def _select_sources(self, metadata, target_id, candidates, count):
        target_pose = metadata.frames[target_id].c2w
        source_poses = np.stack([metadata.frames[frame_id].c2w for frame_id in candidates])
        rotation_distance = _angular_distances(target_pose[:, :3], source_poses[:, :, :3])
        translation_distance = np.linalg.norm(source_poses[:, :, 3] - target_pose[:, 3], axis=1)
        score = 0.7 * (rotation_distance - rotation_distance.min()) / (np.ptp(rotation_distance) + 1e-8)
        score += 0.3 * (translation_distance - translation_distance.min()) / (np.ptp(translation_distance) + 1e-8)
        best = np.argsort(score)[:max(count, min(10, len(candidates)))]
        return [candidates[index] for index in best[:count]]
