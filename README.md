# MU-GeNeRF: Multi-view Uncertainty-guided Generalizable Neural Radiance Fields for Distractor-aware Scene

![MU-GeNeRF pipeline](./assets/pipeline.png)

<p align="center">
  <img src="./assets/comparison.gif" alt="Generalization comparison" />
  <br />
  <em>Generalization result — no per-scene optimization.</em>
</p>

This repository contains the official implementation of **MU-GeNeRF**, a
generalizable neural radiance field method that models multi-view uncertainty
for distractor-aware novel-view synthesis.

## Installation

Clone the repository and create the recommended environment:

```bash
git clone https://github.com/Yanyilucas/MU-GeNeRF.git
cd MU-GeNeRF

conda env create -f environment.yaml -n mugenerf
conda activate mugenerf

pip install uv
uv pip install -r requirements.txt
```

## Dataset Preparation

### Downloading the Datasets

Download the datasets from their respective project pages:

- [DF3DV](https://github.com/johnnylu305/DF3DV)
- [NeRF On-the-go](https://cvg-data.inf.ethz.ch/on-the-go.zip)
- [RobustNeRF](https://storage.googleapis.com/jax3d-public/projects/robustnerf/robustnerf.tar.gz)
  (**cross-domain**)

Please follow the corresponding dataset documentation for licensing, archive
layout, and any required preprocessing before arranging the files according to
the structures below.

The dataset roots and scene splits are defined in:

```text
configs/dl3dv.yaml       # DF3DV
configs/onthego.yaml     # On-the-go
configs/robustnerf.yaml  # RobustNeRF
```

Replace the placeholder paths in these files with paths on your machine before
training or evaluation.

### Dataset Layout

Each scene must provide images, camera metadata, COLMAP geometry, and matching
DINOv2 features. The following is a schematic of the files consumed by the
loader, not a literal directory tree for every dataset; follow the
corresponding dataset documentation and configuration file for the raw layout.

```text
<dataset_root>/
└── <scene>/
    ├── images/ or undistortion_images/
    ├── dino_feature/
    ├── transforms.json and/or split.json
    └── sparse/ or colmap/sparse/
        └── 0/
            ├── cameras.bin       # when required by the dataset
            ├── images.bin        # when required by the dataset
            └── points3D.bin
```

DF3DV additionally uses shard directories and stores its metadata and images
under `<scene>-All/`; RobustNeRF derives its `clutter`/`extra` split from
COLMAP `images.bin` and does not use `split.json`.

## DINOv2 Feature Extraction

Extract DINOv2 ViT-S/14 features before training or evaluation. Features are
written to each scene's `dino_feature/` directory; missing features cause data
loading to fail.

```bash
python scripts/extract_dino_features.py --dataset df3dv --split all --device cuda
python scripts/extract_dino_features.py --dataset onthego --split all --device cuda
python scripts/extract_dino_features.py --dataset robustnerf --split all --device cuda
```

## Pretrained Checkpoint

The pretrained MU-GeNeRF checkpoint is available at the private Hugging Face
repository [YaNYilucas/MU-GeNeRF](https://huggingface.co/YaNYilucas/MU-GeNeRF).
The published weights are available as
[`model.ckpt`](https://huggingface.co/YaNYilucas/MU-GeNeRF/blob/main/model.ckpt).

Download `model.ckpt` from the repository and place it at the path expected by
the evaluation scripts:

```text
ckpts/epoch-epoch=31.ckpt
```

The Hugging Face repository also provides the matching `config.yaml` and
`requirements.txt` files.

## Training and Evaluation

After preparing the datasets and extracting the required features:

```bash
./train.sh
./eval_train.sh
./eval_test.sh
```

`eval_train.sh` evaluates training scenes. `eval_test.sh` evaluates the
configured DF3DV, On-the-go, and RobustNeRF test scenes; RobustNeRF measures
cross-domain generalization because it is not used for training.

## Acknowledgements

This project builds on several excellent open-source projects:

- [ReTR](https://github.com/YixunLiang/ReTR)
- [NeRF On-the-go](https://github.com/cvg/nerf-on-the-go)
- [UP-NeRF](https://github.com/mlvlab/UP-NeRF?tab=readme-ov-file)

We thank the authors for their valuable contributions.
