import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from einops import repeat
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import utils.camera as camera
import utils.ray as ray
from data.datasets.multi_scene import FrameRecord, SceneMetadata, _angular_distances
from utils.colmap import read_cameras_binary, read_next_bytes, read_points3d_xyz_binary, qvec2rotmat
from utils.logger import Logger as cLog


class LegacySceneDataset(Dataset):
    def __init__(self, hparams, split: str, dataset_name: str):
        self.hparams = hparams
        self.split = split
        self.dataset_name = dataset_name
        self.config_prefix = f"dataset.{dataset_name}"
        self.pic_height = hparams["dataset.picH"]
        self.pic_width = hparams["dataset.picW"]
        self.num_src = hparams["dataset.num_src"] if split == "train" else hparams["dataset.num_src_test"]
        self.num_src_in_trainset = self.num_src if split == "train" else hparams["dataset.num_src_test_in_trainset"]
        self.pose_utils = camera.Pose()
        self.transform = transforms.ToTensor()
        self.root = Path(hparams[f"{self.config_prefix}.root"])
        self.feature_root = hparams[f"{self.config_prefix}.feature_root"]
        self.far = hparams[f"{self.config_prefix}.far"]
        self.scenes = list(hparams[f"{self.config_prefix}.scene_splits.{split}"])
        self.metadata: Dict[str, SceneMetadata] = {}
        self.scene_train_ids: Dict[str, List[str]] = {}
        self.scene_img_ids_split: Dict[str, List[str]] = {}
        self.global_idx2scene_idx: List[Tuple[str, int]] = []
        self._load_scenes()
        self.N_images = len(self.global_idx2scene_idx)
        self.N_images_train = sum(len(ids) for ids in self.scene_train_ids.values())

    def _load_scenes(self):
        skipped_scenes = []
        for scene in self.scenes:
            train_ids, test_ids = self._read_scene_split(scene)
            target_ids = train_ids if self.split == "train" else test_ids
            if not self._has_enough_source_frames(train_ids, test_ids):
                skipped_scenes.append(scene)
                continue
            self.scene_train_ids[scene] = train_ids
            self.scene_img_ids_split[scene] = target_ids
            self.global_idx2scene_idx.extend((scene, index) for index in range(len(target_ids)))
        self.scenes = [scene for scene in self.scenes if scene not in skipped_scenes]
        if not self.scenes:
            raise ValueError(f"No valid {self.dataset_name} scenes for split '{self.split}'.")
        if skipped_scenes:
            cLog.warning(f"Skip {len(skipped_scenes)} {self.dataset_name} scene(s) without enough source frames.")

    def _read_scene_split(self, scene: str):
        if self.dataset_name == "onthego":
            split_data = json.loads((self.root / scene / "split.json").read_text())
            return [str(index) for index in split_data["clutter"]], [str(index) for index in split_data["extra"]]

        images = _read_image_poses_binary(self.root / scene / "sparse" / "0" / "images.bin")
        train_ids = [str(image_id) for image_id, image in sorted(images.items()) if "clutter" in image[3]]
        test_ids = [str(image_id) for image_id, image in sorted(images.items()) if "extra" in image[3]]
        if not train_ids or not test_ids:
            raise ValueError(f"RobustNeRF scene '{scene}' must contain clutter and extra frames.")
        return train_ids, test_ids

    def _load_scene(self, scene: str) -> SceneMetadata:
        if self.dataset_name == "onthego":
            return self._load_onthego_scene(scene)
        return self._load_robustnerf_scene(scene)

    def _load_onthego_scene(self, scene: str) -> SceneMetadata:
        scene_root = self.root / scene
        transforms_data = json.loads((scene_root / "transforms.json").read_text())
        split_data = json.loads((scene_root / "split.json").read_text())
        train_ids = [str(index) for index in split_data["clutter"]]
        test_ids = [str(index) for index in split_data["extra"]]
        frame_data = {str(index): frame for index, frame in enumerate(transforms_data["frames"])}
        poses = np.stack([np.asarray(frame_data[frame_id]["transform_matrix"], dtype=np.float32)[:3] for frame_id in train_ids + test_ids])
        poses, world_transform = camera.transform_poses_pca(poses)
        frame_poses = dict(zip(train_ids + test_ids, poses))
        K = self._intrinsics_from_transforms(transforms_data)
        directions = ray.get_ray_directions_RUB(self.pic_height, self.pic_width, K).view(-1, 3)
        ray_bounds = self._build_ray_bounds(
            frame_poses, scene_root / "colmap" / "sparse" / "0" / "points3D.bin", directions, world_transform
        )
        frames = {
            frame_id: self._frame_record(scene_root, frame_id, frame_data[frame_id]["file_path"], frame_poses[frame_id])
            for frame_id in train_ids + test_ids
        }
        return SceneMetadata(scene, frames, train_ids, test_ids, K, directions, ray_bounds)

    def _load_robustnerf_scene(self, scene: str) -> SceneMetadata:
        scene_root = self.root / scene
        sparse_root = scene_root / "sparse" / "0"
        cameras = read_cameras_binary(str(sparse_root / "cameras.bin"))
        images = _read_image_poses_binary(sparse_root / "images.bin")
        train_ids = [str(image_id) for image_id, image in sorted(images.items()) if "clutter" in image[3]]
        test_ids = [str(image_id) for image_id, image in sorted(images.items()) if "extra" in image[3]]
        if not train_ids or not test_ids:
            raise ValueError(f"RobustNeRF scene '{scene}' must contain clutter and extra frames.")
        first_camera = cameras[next(iter(cameras))]
        K = self._intrinsics_from_colmap(first_camera)
        directions = ray.get_ray_directions_RUB(self.pic_height, self.pic_width, K).view(-1, 3)
        frame_poses = {}
        for image_id, image in images.items():
            qvec, tvec, _, _ = image
            rotation = qvec2rotmat(qvec).T
            translation = -rotation @ tvec.reshape(3, 1)
            pose = np.concatenate([rotation, translation], axis=1).astype(np.float32)
            frame_poses[str(image_id)] = (np.vstack([pose, [0, 0, 0, 1]]) @ np.diag([1, -1, -1, 1]))[:3]
        ray_bounds = self._build_ray_bounds(frame_poses, sparse_root / "points3D.bin", directions, np.eye(4, dtype=np.float32))
        frames = {
            frame_id: self._frame_record(scene_root / "images", frame_id, images[int(frame_id)][3], frame_poses[frame_id])
            for frame_id in train_ids + test_ids
        }
        return SceneMetadata(scene, frames, train_ids, test_ids, K, directions, ray_bounds)

    def _intrinsics_from_transforms(self, transforms_data):
        width, height = float(transforms_data["w"]), float(transforms_data["h"])
        fx = transforms_data.get("fl_x", 0.5 * width / np.tan(0.5 * transforms_data["camera_angle_x"]))
        fy = transforms_data.get("fl_y", fx)
        K = np.array([[fx, 0, transforms_data.get("cx", width / 2)], [0, fy, transforms_data.get("cy", height / 2)], [0, 0, 1]], dtype=np.float32)
        K[0, [0, 2]] *= self.pic_width / width
        K[1, [1, 2]] *= self.pic_height / height
        return K

    def _intrinsics_from_colmap(self, camera_data):
        params = camera_data.params
        if camera_data.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            fx = fy = params[0]
            cx, cy = params[1:3]
        else:
            fx, fy, cx, cy = params[:4]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        K[0, [0, 2]] *= self.pic_width / camera_data.width
        K[1, [1, 2]] *= self.pic_height / camera_data.height
        return K

    def _build_ray_bounds(self, frame_poses, points_path, directions, world_transform):
        xyz = read_points3d_xyz_binary(str(points_path))
        if len(xyz) == 0:
            raise ValueError(f"COLMAP point cloud is empty: {points_path}")
        homogeneous_xyz = np.concatenate([xyz, np.ones((len(xyz), 1), dtype=np.float32)], axis=1) @ world_transform.T
        bounds, fars = {}, []
        for frame_id, pose in frame_poses.items():
            c2w = np.vstack([pose, [0, 0, 0, 1]])
            camera_xyz = (homogeneous_xyz @ np.linalg.inv(c2w).T)[:, :3]
            depths = -camera_xyz[camera_xyz[:, 2] < 0, 2]
            bounds[frame_id] = None if len(depths) < 10 else (np.percentile(depths, 0.1), np.percentile(depths, 99.9))
            if bounds[frame_id] is not None:
                fars.append(bounds[frame_id][1])
        if not fars:
            raise ValueError(f"No valid COLMAP depth bounds in {points_path}")
        scale = max(fars) / self.far
        for frame_id in frame_poses:
            frame_poses[frame_id] /= scale
        fallback = (max(0.1, max(fars) * 0.001), max(fars))
        return {
            frame_id: torch.tensor([near / scale * 0.75, far / scale * 1.5], dtype=directions.dtype)
            for frame_id, (near, far) in ((frame_id, bounds[frame_id] or fallback) for frame_id in frame_poses)
        }

    def _frame_record(self, image_root, frame_id, relative_path, pose):
        image_path = image_root / relative_path
        feature_scene_root = image_root if self.dataset_name == "onthego" else image_root.parent
        feature_path = feature_scene_root / self.feature_root / f"{Path(relative_path).stem}.npy"
        if not image_path.is_file():
            raise FileNotFoundError(f"Image does not exist: {image_path}")
        return FrameRecord(frame_id, image_path, feature_path, pose.astype(np.float32))

    def _has_enough_source_frames(self, train_ids, test_ids):
        if self.split == "train":
            return len(train_ids) > self.num_src
        return len(train_ids) >= self.num_src_in_trainset and len(test_ids) - 1 >= self.num_src - self.num_src_in_trainset

    def __len__(self):
        return self.N_images

    def __getitem__(self, index):
        scene_id, target_index = self.global_idx2scene_idx[index]
        metadata = self._get_metadata(scene_id)
        target_id = self.scene_img_ids_split[scene_id][target_index]
        source_ids = self._sample_sources(metadata, target_id)
        target = self._load_frame(metadata, target_id, load_feature=True)
        sources = [self._load_frame(metadata, source_id, load_feature=False) for source_id in source_ids]
        K = torch.tensor(metadata.K, dtype=torch.float32)
        source_c2w = torch.stack([source["c2w"] for source in sources])
        return {
            "scene": scene_id,
            "tar": {"rgb": target["rgb"], "dino": target["dino"], "ray_info": metadata.ray_bounds[target_id].expand(len(metadata.directions), -1), "direction": metadata.directions, "c2w": target["c2w"], "w2c": self.pose_utils.invert(target["c2w"]), "Ks": K, "id_": target_id, "idx": target_index},
            "src": {"rgb": torch.stack([source["rgb"] for source in sources]), "c2w": source_c2w, "w2c": self.pose_utils.invert(source_c2w), "ray_info": torch.cat([metadata.ray_bounds[source_id].expand(len(metadata.directions), -1) for source_id in source_ids]), "direction": repeat(metadata.directions, "hw c -> views hw c", views=self.num_src), "Ks": repeat(K, "x y -> views x y", views=self.num_src), "id_": source_ids, "idx": torch.tensor([(metadata.train_ids + metadata.test_ids).index(source_id) for source_id in source_ids])},
        }

    def _get_metadata(self, scene: str):
        if scene not in self.metadata:
            self.metadata[scene] = self._load_scene(scene)
        return self.metadata[scene]

    def _load_frame(self, metadata, frame_id, load_feature):
        record = metadata.frames[frame_id]
        with Image.open(record.image_path) as image:
            image = image.convert("RGB").resize((self.pic_width, self.pic_height), Image.LANCZOS)
        frame = {
            "rgb": self.transform(image).view(3, -1).permute(1, 0),
            "c2w": torch.tensor(record.c2w, dtype=torch.float32),
        }
        if load_feature:
            if not record.feature_path.is_file():
                raise FileNotFoundError(
                    f"Missing DINO feature: {record.feature_path}. Extract features before training with "
                    f"`python scripts/extract_dino_features.py --dataset {self.dataset_name} --split all --device cuda`."
                )
            feature = np.load(record.feature_path)
            frame["dino"] = torch.tensor(feature, dtype=torch.float32)
        return frame

    def _sample_sources(self, metadata, target_id):
        groups = [([frame_id for frame_id in metadata.train_ids if frame_id != target_id], self.num_src)] if self.split == "train" else [(metadata.train_ids, self.num_src_in_trainset), ([frame_id for frame_id in metadata.test_ids if frame_id != target_id], self.num_src - self.num_src_in_trainset)]
        source_ids = []
        for candidates, count in groups:
            if count:
                source_ids.extend(self._select_sources(metadata, target_id, candidates, count))
        return source_ids

    def _select_sources(self, metadata, target_id, candidates, count):
        target_pose = metadata.frames[target_id].c2w
        source_poses = np.stack([metadata.frames[frame_id].c2w for frame_id in candidates])
        rotation = _angular_distances(target_pose[:, :3], source_poses[:, :, :3])
        translation = np.linalg.norm(source_poses[:, :, 3] - target_pose[:, 3], axis=1)
        score = 0.7 * (rotation - rotation.min()) / (np.ptp(rotation) + 1e-8) + 0.3 * (translation - translation.min()) / (np.ptp(translation) + 1e-8)
        selected = np.argsort(score)[:max(count, min(10, len(candidates)))]
        return [candidates[index] for index in selected[:count]]


class OntheGoDataset(LegacySceneDataset):
    def __init__(self, hparams, split="train"):
        super().__init__(hparams, split, "onthego")


class RobustNeRFDataset(LegacySceneDataset):
    def __init__(self, hparams, split="train"):
        super().__init__(hparams, split, "robustnerf")


def _read_image_poses_binary(path):
    images = {}
    with path.open("rb") as file:
        image_count = read_next_bytes(file, 8, "Q")[0]
        for _ in range(image_count):
            properties = read_next_bytes(file, 64, "idddddddi")
            image_id = properties[0]
            name_bytes = bytearray()
            character = read_next_bytes(file, 1, "c")[0]
            while character != b"\x00":
                name_bytes.extend(character)
                character = read_next_bytes(file, 1, "c")[0]
            point_count = read_next_bytes(file, 8, "Q")[0]
            file.seek(24 * point_count, 1)
            images[image_id] = (
                np.asarray(properties[1:5], dtype=np.float64),
                np.asarray(properties[5:8], dtype=np.float64),
                properties[8],
                name_bytes.decode("utf-8"),
            )
    return images
