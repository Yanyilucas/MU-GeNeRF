import os
import random
import argparse


import torch
import numpy as np

from pytorch_lightning import Trainer
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar,EarlyStopping

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from models.MUGeNeRF import MUGeNeRF
from configs.config import parse_args, save_yaml
from utils.logger import Logger as cLog
from datetime import datetime

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_partial_checkpoint_weights(system, ckpt_path):
    if ckpt_path is None:
        return

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    checkpoint_state_dict = checkpoint.get("state_dict", checkpoint)
    current_state_dict = system.state_dict()
    state_dict = {
        key: value
        for key, value in checkpoint_state_dict.items()
        if key in current_state_dict and current_state_dict[key].shape == value.shape
    }
    skipped_keys = set(checkpoint_state_dict) - set(state_dict)
    missing_keys, unexpected_keys = system.load_state_dict(state_dict, strict=False)

    if missing_keys:
        cLog.warning(
            f"Keep {len(missing_keys)} missing model parameter(s) at their initialized values."
        )
    if skipped_keys or unexpected_keys:
        cLog.warning(
            "Skip "
            f"{len(skipped_keys) + len(unexpected_keys)} unexpected or incompatible "
            "checkpoint parameter(s)."
        )
    cLog.info(f"Loaded model weights from {ckpt_path} without restoring optimizer state.")
    
def main(hparams):
    formatT = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    setup_seed(hparams['seed'])
    # scene_name = "&".join(sorted([s.split("-")[-1] for s in hparams["scenes"]]))
    exp_name = hparams["exp_name"] + formatT if hparams["debug"] else hparams["exp_name"]
    save_dir = os.path.join(hparams["output_dir"], exp_name)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"==============={exp_name}===============") 
    resume_ckpt = hparams["resume_ckpt"]
    if resume_ckpt is not None:
        print(f"Resume training state from {resume_ckpt}.")
    elif os.path.isfile(os.path.join(save_dir, "ckpts/last.ckpt")):
        resume_ckpt = os.path.join(save_dir, "ckpts/last.ckpt")
        hparams["resume_ckpt"] = resume_ckpt
        print("Resume training state from last checkpoint.")
        
    
    system = MUGeNeRF(hparams)
    load_weights_ckpt = hparams["load_weights_ckpt"]
    if resume_ckpt is not None and load_weights_ckpt is not None:
        raise ValueError("resume_ckpt and load_weights_ckpt are mutually exclusive.")
    if load_weights_ckpt is not None:
        load_partial_checkpoint_weights(system, load_weights_ckpt)
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(save_dir, "ckpts"),
        filename="epoch-{epoch}",
        save_top_k=hparams["val.ckpt.save_top_k"],
        monitor=f"val/{hparams['val.ckpt.monitor']}",
        mode=hparams["val.ckpt.mode"],
        every_n_epochs=hparams["val.ckpt.every_n_epochs"],
        save_last=hparams["val.ckpt.save_last"],
    )
    pbar = TQDMProgressBar(refresh_rate=1)
    callbacks = [checkpoint_callback, pbar]
    
    if hparams['debug']:
        cLog.info(f"Debug mode")
        logger = None
    else:
        # load_dotenv()
        # api_key = os.getenv("WANDB_API_KEY")
        # if api_key is None:
        #     raise ValueError("Please set the WANDB_API_KEY environment variable.")
        import wandb
        wandb.login()
        project_name = hparams["project_name"]
        logger = WandbLogger(name=exp_name, project=project_name)
        cLog.info(f"Using wandb logger: {project_name}/{exp_name}")
        
    trainer = Trainer(
        max_epochs=hparams["max_epochs"],
        callbacks=callbacks,
        logger=logger,
        enable_model_summary=False,
        check_val_every_n_epoch=hparams["val.log_interval"],
        devices = hparams["num_gpus"],
        accelerator="auto",
        strategy="ddp" if hparams["num_gpus"] > 1 else 'auto',
        num_sanity_val_steps=hparams["num_sanity_val_steps"],
        benchmark=True,
        profiler="simple" if hparams["num_gpus"] == 1 else None,
        accumulate_grad_batches = hparams["train.gradient_accumulation_steps"],
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
    )
    
    save_yaml(hparams, os.path.join(save_dir, "config.yaml"))
    
    if hparams["mode"]== 'train':
        trainer.fit(system, ckpt_path=resume_ckpt)
    elif hparams["mode"] == 'eval':
        trainer.validate(system, ckpt_path=resume_ckpt)
    else:
        raise ValueError(f"Unknown mode: {hparams['mode']}. Please use 'train' or 'eval'.")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['train', 'eval'], required=True, help="Run mode: 'train' or 'eval'")
    parser.add_argument('--config', type=str, default=None, help="Optional config file to merge on top of configs/default.yaml")
    parser.add_argument('--opts', nargs='*', default=None, help="Override config values as key value pairs, e.g. --opts output_dir /tmp exp_name exp1")
    hparams = parse_args(parser)
    hparams['mode'] = hparams.get('mode', 'train')  # Default to 'train' if not set
    main(hparams)
