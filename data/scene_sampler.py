import random
from collections import defaultdict

import torch
from torch.utils.data import Sampler


def _dataset_name(scene):
    return scene.split(":", 1)[0] if ":" in scene else "default"


def _resolve_dataset_weights(scene_to_indices, dataset_weights):
    dataset_to_scenes = defaultdict(list)
    for scene in scene_to_indices:
        dataset_to_scenes[_dataset_name(scene)].append(scene)
    if dataset_weights is None:
        return dict(dataset_to_scenes), None

    active_datasets = set(dataset_to_scenes)
    unknown_datasets = set(dataset_weights) - active_datasets
    if unknown_datasets:
        raise ValueError(f"Sampling weights contain unavailable datasets: {sorted(unknown_datasets)}.")
    weights = {dataset_name: float(dataset_weights.get(dataset_name, 1.0)) for dataset_name in dataset_to_scenes}
    if any(weight < 0.0 for weight in weights.values()) or sum(weights.values()) <= 0.0:
        raise ValueError("Dataset sampling weights must be non-negative and sum to a positive value.")
    return dict(dataset_to_scenes), weights


class PerDatasetRandomSampler(Sampler):
    """Sample a fixed number of targets from each enabled dataset."""

    def __init__(self, dataset, num_samples, seed=0, sample_mode="random"):
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative.")

        self.num_samples = num_samples
        self.seed = seed
        self.sample_mode = self._validate_sample_mode(sample_mode)
        self.dataset_to_indices = self._build_dataset_index(dataset)
        if not self.dataset_to_indices:
            raise ValueError("Dataset has no samples for train visualization.")
        self.dataset_names = sorted(self.dataset_to_indices)
        self._iteration = 0

    def __iter__(self):
        rng = random.Random(self._iteration_seed())
        self._iteration += 1

        return iter(
            index
            for dataset_name in self.dataset_names
            for index in rng.sample(
                self.dataset_to_indices[dataset_name],
                min(self.num_samples, len(self.dataset_to_indices[dataset_name])),
            )
        )

    def __len__(self):
        return sum(min(self.num_samples, len(indices)) for indices in self.dataset_to_indices.values())

    def _validate_sample_mode(self, sample_mode):
        supported_modes = ("fixed", "random")
        if sample_mode not in supported_modes:
            modes = ", ".join(supported_modes)
            raise ValueError(f"sample_mode must be one of: {modes}.")
        return sample_mode

    def _iteration_seed(self):
        if self.sample_mode == "fixed":
            return self.seed
        return self.seed + self._iteration

    @staticmethod
    def _build_dataset_index(dataset):
        if not hasattr(dataset, "global_idx2scene_idx"):
            raise ValueError("Dataset must expose scene index metadata for train visualization sampling.")

        dataset_to_indices = defaultdict(list)
        for global_idx, (scene, _) in enumerate(dataset.global_idx2scene_idx):
            dataset_to_indices[_dataset_name(scene)].append(global_idx)
        return dict(dataset_to_indices)


class RandomDisplaySampler(Sampler):
    """Select validation targets from each dataset's configured scene quota."""

    def __init__(self, dataset, scene_counts=None, all_targets=False, seed=0):
        scene_counts = scene_counts or {}
        if any(type(count) is not int or count < 0 for count in scene_counts.values()):
            raise ValueError("Display scene counts must be non-negative integers.")

        self.scene_counts = scene_counts
        self.all_targets = all_targets
        self.seed = seed
        self.scene_to_indices = self._build_scene_index(dataset)
        self.dataset_to_scenes = self._group_scenes_by_dataset(self.scene_to_indices)
        if not self.dataset_to_scenes:
            raise ValueError("Dataset has no validation samples.")
        self.selected_indices = self._select_indices()

    def set_epoch(self, epoch):
        """Keep the initial display selection when Lightning advances an epoch."""

    def __iter__(self):
        return iter(self._shard_indices(self.selected_indices))

    def __len__(self):
        return len(self._shard_indices(self.selected_indices))

    def _select_indices(self):
        rng = random.Random(self.seed)
        selected_indices = []
        for dataset_name, scenes in sorted(self.dataset_to_scenes.items()):
            scene_count = self.scene_counts.get(dataset_name)
            selected_scenes = rng.sample(scenes, min(scene_count, len(scenes))) if scene_count is not None else scenes
            for scene in selected_scenes:
                if self.all_targets:
                    selected_indices.extend(self.scene_to_indices[scene])
                else:
                    selected_indices.append(rng.choice(self.scene_to_indices[scene]))
        return selected_indices

    @staticmethod
    def _shard_indices(indices):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return indices[torch.distributed.get_rank()::torch.distributed.get_world_size()]
        return indices

    @staticmethod
    def _build_scene_index(dataset):
        if not hasattr(dataset, "global_idx2scene_idx"):
            raise ValueError("Dataset must expose scene index metadata for random display sampling.")

        scene_to_indices = defaultdict(list)
        for global_idx, (scene, _) in enumerate(dataset.global_idx2scene_idx):
            scene_to_indices[scene].append(global_idx)
        return dict(scene_to_indices)

    @staticmethod
    def _group_scenes_by_dataset(scene_to_indices):
        dataset_to_scenes = defaultdict(list)
        for scene, indices in scene_to_indices.items():
            if indices:
                dataset_to_scenes[_dataset_name(scene)].append(scene)
        return {
            dataset_name: sorted(scenes)
            for dataset_name, scenes in dataset_to_scenes.items()
        }


class SceneBalancedSampler(Sampler):
    """Uniformly sample scenes, then target frames, for one training epoch."""

    def __init__(self, dataset, num_samples, seed=0, dataset_weights=None):
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        self.num_samples = num_samples
        self.seed = seed
        self.scene_to_indices = self._build_scene_index(dataset)
        self.scenes = sorted(scene for scene, indices in self.scene_to_indices.items() if indices)
        if not self.scenes:
            raise ValueError("Dataset has no scene samples.")
        self.dataset_to_scenes, self.dataset_weights = _resolve_dataset_weights(self.scene_to_indices, dataset_weights)
        self.dataset_names = sorted(self.dataset_to_scenes)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        samples = []
        for _ in range(self.num_samples):
            scene = self._sample_scene(generator)
            scene_samples = self.scene_to_indices[scene]
            target_index = torch.randint(len(scene_samples), (1,), generator=generator).item()
            samples.append(scene_samples[target_index])
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            samples = samples[rank::world_size]
        self.epoch += 1
        return iter(samples)

    def _sample_scene(self, generator):
        if self.dataset_weights is None:
            scene_index = torch.randint(len(self.scenes), (1,), generator=generator).item()
            return self.scenes[scene_index]
        weights = torch.tensor([self.dataset_weights[name] for name in self.dataset_names], dtype=torch.float)
        dataset_index = torch.multinomial(weights, 1, generator=generator).item()
        scenes = self.dataset_to_scenes[self.dataset_names[dataset_index]]
        scene_index = torch.randint(len(scenes), (1,), generator=generator).item()
        return scenes[scene_index]

    def __len__(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return (self.num_samples + torch.distributed.get_world_size() - 1) // torch.distributed.get_world_size()
        return self.num_samples

    @staticmethod
    def _build_scene_index(dataset):
        scene_to_indices = defaultdict(list)
        if hasattr(dataset, "global_idx2scene_idx"):
            for global_idx, (scene, _) in enumerate(dataset.global_idx2scene_idx):
                scene_to_indices[scene].append(global_idx)
            return dict(scene_to_indices)

        if hasattr(dataset, "global_idx_to_dataset_idx") and hasattr(dataset, "datasets"):
            for global_idx, (dataset_id, local_idx) in enumerate(dataset.global_idx_to_dataset_idx):
                local_dataset = dataset.datasets[dataset_id]
                if not hasattr(local_dataset, "global_idx2scene_idx"):
                    raise ValueError("Mixed dataset child must expose global_idx2scene_idx.")
                scene, _ = local_dataset.global_idx2scene_idx[local_idx]
                scene_to_indices[scene].append(global_idx)
            return dict(scene_to_indices)

        raise ValueError("Dataset must expose scene index metadata for balanced sampling.")
