from torch.utils.data import Dataset


def enabled_dataset_names(hparams):
    return tuple(
        key.removeprefix("dataset.sampling_weights.")
        for key, weight in hparams.items()
        if key.startswith("dataset.sampling_weights.") and float(weight) > 0.0
    )


class MultiDataset(Dataset):
    def __init__(self, hparams, split, dataset_classes):
        self.datasets = []
        self.global_idx_to_dataset_idx = []
        self.global_idx2scene_idx = []
        self.scenes = []
        self.scene_img_ids_split = {}
        self.N_images_train = 0
        dataset_names = (
            enabled_dataset_names(hparams)
            if split == "train"
            else tuple(dataset_classes)
        )
        for dataset_name in dataset_names:
            if dataset_name not in dataset_classes:
                raise ValueError(f"Unsupported dataset in sampling_weights: {dataset_name}.")
            dataset = dataset_classes[dataset_name](hparams, split)
            dataset_index = len(self.datasets)
            self.datasets.append(dataset)
            self.N_images_train += dataset.N_images_train
            for local_index, (scene, scene_index) in enumerate(dataset.global_idx2scene_idx):
                scene_key = f"{dataset_name}:{scene}"
                self.global_idx_to_dataset_idx.append((dataset_index, local_index))
                self.global_idx2scene_idx.append((scene_key, scene_index))
            self.scenes.extend(f"{dataset_name}:{scene}" for scene in dataset.scenes)
            self.scene_img_ids_split.update(
                {f"{dataset_name}:{scene}": ids for scene, ids in dataset.scene_img_ids_split.items()}
            )
        if not self.datasets:
            raise ValueError("dataset.sampling_weights must enable at least one dataset.")
        self.N_images = len(self.global_idx_to_dataset_idx)

    def __len__(self):
        return self.N_images

    def __getitem__(self, index):
        dataset_index, local_index = self.global_idx_to_dataset_idx[index]
        batch = self.datasets[dataset_index][local_index]
        batch["scene"] = self.global_idx2scene_idx[index][0]
        return batch
