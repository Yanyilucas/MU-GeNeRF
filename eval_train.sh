#!/usr/bin/env bash
set -euo pipefail

python scripts/run.py \
  --mode eval \
  --opts \
    resume_ckpt ./ckpts/epoch-epoch=31.ckpt \
    exp_name MU-GeNeRF_eval_train \
    dataset.num_src_test_in_trainset 0 \
    num_sanity_val_steps 0 \
    val.chunk_size 4096 \
    val.disp.eval_train True \
    val.disp.all_targets True \
    val.disp.scene_counts.df3dv None \
    val.disp.scene_counts.onthego None \
    val.disp.scene_counts.robustnerf 0 \
    val.disp.train_samples_per_dataset 0 \
    val.disp.local_save_dir ./eval_output
