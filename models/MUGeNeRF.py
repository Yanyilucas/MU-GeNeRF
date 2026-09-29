import json
import wandb
import torch
import torch.nn.functional as F
import numpy as np
import os
import utils.ray as ray_utils
import utils.visualization as viz_utils
from models.loss import Loss
from models.feat_extractor.dfnet import DFNet
from models.dino_var_extractor import DinoVarExtractor
from models.ray_transformer import RayTransformer
from data.datasets import MultiDataset, dataset_dict
from data.datasets.mix import enabled_dataset_names
from data.scene_sampler import PerDatasetRandomSampler, RandomDisplaySampler, SceneBalancedSampler
from utils.metric import eval_image_metrics
from torch.utils.data import DataLoader
from pytorch_lightning import LightningModule
from utils.logger import Logger as cLog
from einops import rearrange, reduce, repeat
from utils.optim import (
    get_learning_rate,
    get_scheduler,
    get_optimizer_param,
)
from PIL import Image


class MUGeNeRF(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.fine = hparams["nerf.N_importance"] > 0
        self.lossfunc = Loss(hparams)
        self._validation_static_images_logged = False
        self._logged_validation_static_images_this_epoch = False
        self._eval_metrics = {}
        
        self.model_setup()

    def setup(self, stage):
        self.dataset_setup()
        
    
    def dataset_setup(self):
        cLog.info(" <<<<<< Dataset Setup <<<<<<")
        eval_train = self.hparams["val.disp.eval_train"]
        if self.hparams['mode'] == "train":
            self.train_dataset = MultiDataset(self.hparams, "train", dataset_dict)
            self.val_dataset = (
                self.train_dataset
                if eval_train
                else MultiDataset(self.hparams, "val", dataset_dict)
            )
        else:
            eval_split = "train" if eval_train else "test"
            self.val_dataset = MultiDataset(self.hparams, eval_split, dataset_dict)
        cLog.info(" >>>>>> Dataset Setup >>>>>>")
    
    def model_setup(self):
        cLog.info(" <<<<<< Model Setup <<<<<<")
        self.train_modules_src = torch.nn.ModuleDict()
        self.train_modules_tar = torch.nn.ModuleDict()
        
        #* Target uncertainty extractor
        cLog.info(" --- Target Uncertainty Extractor Setup ---")
        self.train_modules_tar['tarVarExtractor'] = DinoVarExtractor(
            UpsampleH=self.hparams["dataset.picH"],UpsampleW=self.hparams["dataset.picW"],
            dino_dim=self.hparams["model.dino_dim"],
            var_dim=self.hparams["model.var_dim"],
            variance_init=self.hparams["model.target_variance_init"],
        )
        self.tarVarExtractor = self.train_modules_tar['tarVarExtractor']
        
        #* Source feature extractor
        cLog.info(" --- Feature Extractor Setup ---")
        self.train_modules_src['featExtractor'] = DFNet(self.hparams)
        self.featExtractor = self.train_modules_src['featExtractor']
        
        #* Ray Transformer
        cLog.info(" --- Ray Transformer Setup ---")
        self.train_modules_src['RayTransformer'] = RayTransformer(hparams = self.hparams)
        self.RayTransformer = self.train_modules_src['RayTransformer']
        cLog.info(" >>>>>> Model Setup >>>>>>")
    
    def configure_optimizers(self):
        param_groups = []
        # ---- src branch ----
        src_lr = self.hparams["optimizer.groups.src_branch.lr"]
        src_params = []
        for m in self.train_modules_src.values():
            src_params += [p for p in m.parameters() if p.requires_grad]

        param_groups.append({
            "name": "src_branch",
            "params": src_params,
            "lr": src_lr,
        })
        # ---- tar branch ----
        tar_lr = self.hparams["optimizer.groups.tar_branch.lr"]
        tar_params = []
        for m in self.train_modules_tar.values():
            tar_params += [p for p in m.parameters() if p.requires_grad]

        param_groups.append({
            "name": "tar_branch",
            "params": tar_params,
            "lr": tar_lr,
        })
        

        optimizer = get_optimizer_param(self.hparams["optimizer.type"], param_groups)
        scheduler = get_scheduler(
            self.hparams["optimizer.scheduler.type"],
            lr=self.hparams["optimizer.lr"],
            lr_end=self.hparams["optimizer.scheduler.lr_end"],
            max_step=self.trainer.estimated_stepping_batches,
            optimizer=optimizer,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
        
    def train_dataloader(self):
        num_samples = self.hparams.get("dataset.train_samples_per_epoch") or len(self.train_dataset)
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams["train.batch_size"],
            sampler=SceneBalancedSampler(
                self.train_dataset,
                num_samples=num_samples,
                seed=self.hparams["seed"],
                dataset_weights=self._dataset_sampling_weights(),
            ),
            pin_memory=False,
            **self._dataloader_worker_kwargs(self.hparams["train.num_workers"]),
        )

    def val_dataloader(self):
        val_sampler = None
        if self._uses_display_scene_sampling():
            val_sampler = RandomDisplaySampler(
                dataset=self.val_dataset,
                scene_counts=self._display_scene_counts(),
                all_targets=self.hparams.get("val.disp.all_targets", False),
                seed=self.hparams["seed"],
            )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            sampler=val_sampler,
            pin_memory=False,
            **self._dataloader_worker_kwargs(self.hparams["val.num_workers"]),
        )
        if not self._use_train_sample_visualization():
            return val_loader

        train_visual_sampler = PerDatasetRandomSampler(
            dataset=self.train_dataset,
            num_samples=self.hparams["val.disp.train_samples_per_dataset"],
            seed=self.hparams["seed"],
        )
        train_visual_loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            sampler=train_visual_sampler,
            pin_memory=False,
            **self._dataloader_worker_kwargs(self.hparams["val.num_workers"]),
        )
        return [val_loader, train_visual_loader]

    @staticmethod
    def _dataloader_worker_kwargs(num_workers):
        worker_kwargs = {"num_workers": num_workers}
        if num_workers > 0:
            worker_kwargs["multiprocessing_context"] = "spawn"
        return worker_kwargs

    def _use_train_sample_visualization(self):
        return (
            self.hparams["mode"] == "train"
            and self.hparams.get("val.disp.train_samples_per_dataset", 0) > 0
        )

    def _display_scene_counts(self):
        return {
            dataset_name: self.hparams[f"val.disp.scene_counts.{dataset_name}"]
            for dataset_name in dataset_dict
            if (
                f"val.disp.scene_counts.{dataset_name}" in self.hparams
                and self.hparams[f"val.disp.scene_counts.{dataset_name}"] is not None
            )
        }

    def _uses_display_scene_sampling(self):
        return (
            bool(self._display_scene_counts())
            or not self.hparams.get("val.disp.all_targets", False)
        )

    def _dataset_sampling_weights(self):
        return {
            dataset_name: self.hparams[f"dataset.sampling_weights.{dataset_name}"]
            for dataset_name in enabled_dataset_names(self.hparams)
        }

    def _should_log_static_validation_images(self, is_train_sample_visualization):
        if is_train_sample_visualization or self.hparams["mode"] != "train":
            return True
        return not self.trainer.sanity_checking and not self._validation_static_images_logged

    def on_validation_epoch_start(self):
        if self.hparams["mode"] == "eval" and self.hparams.get("val.disp.local_save_dir"):
            self._eval_metrics = {}

    def on_validation_epoch_end(self):
        if self.hparams["mode"] == "eval" and self.hparams.get("val.disp.local_save_dir"):
            self._write_eval_metrics()
        if self._logged_validation_static_images_this_epoch:
            self._validation_static_images_logged = True
        self._logged_validation_static_images_this_epoch = False

    @staticmethod
    def _single_validation_id(image_ids):
        if isinstance(image_ids, torch.Tensor):
            if image_ids.numel() != 1:
                raise ValueError(f"Validation requires one target image per batch, got {image_ids.numel()} ids.")
            return image_ids.item()
        if len(image_ids) != 1:
            raise ValueError(f"Validation requires one target image per batch, got {len(image_ids)} ids.")
        return image_ids[0]

    def _eval_split_name(self):
        return "train_pred" if self.hparams["val.disp.eval_train"] else "test_pred"

    def _eval_scene_dir(self, scene):
        dataset_name, separator, scene_name = scene.partition(":")
        if not separator:
            raise ValueError(f"Expected scene key '<dataset>:<scene>', got '{scene}'.")
        return os.path.join(
            self.hparams["val.disp.local_save_dir"],
            dataset_name,
            self._eval_split_name(),
            scene_name,
        )

    def _record_eval_metrics(self, scene, target_id, metrics):
        scene_metrics = self._eval_metrics.setdefault(scene, {})
        scene_metrics[str(target_id)] = {
            name: float(value) for name, value in metrics.items()
        }

    def _write_eval_metrics(self):
        gathered_metrics = [self._eval_metrics]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered_metrics = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered_metrics, self._eval_metrics)
        if not self.trainer.is_global_zero:
            return

        merged_metrics = {}
        for rank_metrics in gathered_metrics:
            for scene, image_metrics in rank_metrics.items():
                merged_metrics.setdefault(scene, {}).update(image_metrics)
        for scene, image_metrics in merged_metrics.items():
            metric_names = tuple(next(iter(image_metrics.values())))
            mean_metrics = {
                name: sum(values[name] for values in image_metrics.values()) / len(image_metrics)
                for name in metric_names
            }
            output_path = os.path.join(self._eval_scene_dir(scene), "metrics.json")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w") as file:
                json.dump(
                    {"per_image": image_metrics, "mean": mean_metrics},
                    file,
                    indent=2,
                )

    def forward(self,inputs):
        rays = inputs['rays']  # (B, chunk, 8)
        B, N_rays, _ = rays.shape
        N_samples,N_importance = self.hparams["nerf.N_samples"], self.hparams["nerf.N_importance"]
        perturb = self.hparams["nerf.perturb"]
        rays_o, rays_d = rays[:, :, 0:3], rays[:, :, 3:6]  # both (B N_rays, 3)
        near, far = rays[:, :, 6:7], rays[:, :, 7:8]  # both (B N_rays, 1)
        input_dir = rays_d
        src_feat_maps = inputs['src_feat_maps']  # B NV C H/f_s W/f_s
        src_rgb_maps  = inputs['src_rgb_maps']  #  B NV 3 H W
        img_idx = torch.tensor([inputs['img_idx']], device=self.device).expand(B, N_rays)
       
       #z_vals
        z_steps = torch.linspace(0, 1, N_samples, device=self.device)
        z_vals = near * (1 - z_steps) + far * z_steps
        z_vals = z_vals.expand(B, N_rays, N_samples)  # B RN SN
        if perturb > 0:  # Random jitter applied to sampled points
            z_vals_mid = 0.5 * (z_vals[:, :, :-1] + z_vals[:, :, 1:])  # (B N_rays, N_samples-1) 
            upper = torch.cat([z_vals_mid, z_vals[:, :, -1:]], -1)
            lower = torch.cat([z_vals[:, :, :1], z_vals_mid], -1)
            perturb_rand = perturb * torch.rand_like(z_vals)
            z_vals = lower + (upper - lower) * perturb_rand 
        

        xyz_coarse = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * rearrange(z_vals, "B n1 n2 ->B n1 n2 1")
        inputs["src_feat_maps"] = src_feat_maps
        inputs["src_rgb_maps"] = src_rgb_maps
        inputs["input_xyz"] = xyz_coarse
        inputs["input_dir"] = repeat(input_dir, "B n1 c -> B (n1 n2) c", n2=N_samples).detach()
        inputs["z_vals"] = z_vals  # B RN SN
        
        RayTransOut = self.RayTransformer(inputs)
        
        if self.fine:
            weights_coarse = RayTransOut["weights"]  # B RN SN
            
            z_vals_mid = 0.5 * (z_vals[:, :, :-1] + z_vals[:, :, 1:])  # B RN SN-1
            z_vals_ = ray_utils.sample_pdf(
                z_vals_mid,
                weights_coarse[:, :, 1:-1].detach(),
                N_importance,
                det=(perturb == 0),
            )
            z_vals = torch.sort(torch.cat([z_vals, z_vals_], -1), -1)[0]
            xyz_fine = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * rearrange(z_vals, "B n1 n2 ->B n1 n2 1")
            
            inputs['input_xyz'] = xyz_fine
            inputs["input_dir"] = repeat(input_dir, "B n1 c -> B (n1 n2) c", n2=N_samples + N_importance).detach()
            inputs["z_vals"] = z_vals  # B RN SN

            RayTransOut = self.RayTransformer(inputs)
        
        return RayTransOut
            
            
               
    def training_step(self,batch,batch_nb):
        batch_size = self.hparams['train.batch_size']
        H = self.hparams["dataset.picH"]
        W = self.hparams["dataset.picW"]
        chunk_size = self.hparams["train.chunk_size"]
        chunk_size = (chunk_size // 9) * 9

        tar_var = self.tarVarExtractor(batch['tar']['dino'])
        tar_var = rearrange(tar_var, "B H W C -> B (H W) C")
        pose = batch["tar"]["c2w"]

        ray_idx = ray_utils.sample_ray_idx(
            batch_size=batch_size,
            H=H,
            W=W,
            N_rays=chunk_size,
            device=self.device,
        )

        ray_infos = torch.gather(
            batch["tar"]["ray_info"],
            index=repeat(ray_idx, "B Chunk -> B Chunk Dim2", Dim2=2),
            dim=1,
        )

        directions = torch.gather(
            batch["tar"]["direction"],
            index=repeat(ray_idx, "B Chunk -> B Chunk Dim3", Dim3=3),
            dim=1,
        )

        tar_rgb = torch.gather(
            batch["tar"]["rgb"],
            index=repeat(ray_idx, "B Chunk -> B Chunk Dim3", Dim3=3),
            dim=1,
        )
        tar_var = ray_utils.sample_tar_var_with_grid(tar_var=tar_var, ray_idx=ray_idx, orig_size=(H, W))
        
        # --- src feats ---
        src_rgb_maps = batch["src"]["rgb"]  # B NV H W 3
        src_rgb_maps = rearrange(src_rgb_maps, "B NV (H W) DimRGB -> (B NV) DimRGB H W", H=H)
        src_feat_maps = self.featExtractor(src_rgb_maps)  # (B NV) C(128) H/f_s W/f_s
        src_rgb_maps = rearrange(src_rgb_maps, "(B NV) DimRGB H W -> B NV DimRGB H W", B=batch_size)
        src_feat_maps = rearrange(src_feat_maps, "(B NV) C Hf Wf -> B NV C Hf Wf", B=batch_size)
        rays_o, rays_d = ray_utils.get_batch_rays(directions, pose)  # both (B,chunk,3)
        rays = torch.cat([rays_o, rays_d, ray_infos], -1)  # (B chunk 8)

        forward_inputs = {
            'src_feat_maps': src_feat_maps,
            'src_rgb_maps': src_rgb_maps,
            'img_idx': batch_nb,
            'rays': rays,
            'tar_K': batch["tar"]["Ks"],
            'tar_w2c': batch["tar"]["w2c"],
            'tar_c2w': batch["tar"]["c2w"],
            'src_w2c': batch["src"]["w2c"],
            'src_c2w': batch["src"]["c2w"],
            'src_Ks': batch["src"]["Ks"],
        }


        results = self.forward(forward_inputs)
        results["tar_rgb"] = rearrange(tar_rgb, "B RN Dim3 -> B Dim3 RN")  # (B, C, N_rays)
        results["tar_var"] = rearrange(tar_var, "B RN DimX -> B DimX RN")
        results['var'] = results['src_var'] + results["tar_var"]
        l_ret = self.lossfunc(results)

        loss = l_ret["all"]
        self.log("train/loss", loss, batch_size=batch_size, prog_bar=True)
        for k, v in l_ret.items():
            if k != "all":
                self.log(f"train/{k}", v, batch_size=batch_size)
                
        self.log_lrs(batch_size)
        return loss
    
    def grad_debug(self):
        cLog.set_level("DEBUG")
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue  # Skip parameters that do not require gradients
            if param.grad is not None:
                cLog.debug(f"Gradient for {name}: {param.grad.norm()}")
            else:
                cLog.debug(f"No gradient for {name}")
    
    def _save_eval_local_results(self, val_results, batch, scene, image_id):
        save_root = self.hparams.get("val.disp.local_save_dir", "")
        if not save_root:
            return  # No local saving if directory is not specified
        save_root = self._eval_scene_dir(scene)
        image_dir = os.path.join(save_root, str(image_id))
        os.makedirs(image_dir, exist_ok=True)

        def save_rgb_png(image_tensor, path):
            image_np = (image_tensor.detach().clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
            Image.fromarray(image_np).save(path)

        def tensor_to_numpy(value, dtype=None, squeeze_batch=False):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            elif isinstance(value, np.ndarray):
                value = value
            elif isinstance(value, (list, tuple)):
                value = np.asarray([tensor_to_numpy(v).reshape(-1) for v in value])
            else:
                value = np.asarray(value)

            if squeeze_batch and value.ndim > 0 and value.shape[0] == 1:
                value = value[0]
            if dtype is not None:
                value = value.astype(dtype)
            return value

        def ids_to_numpy(value):
            ids = tensor_to_numpy(value).reshape(-1)
            try:
                return ids.astype(np.int64)
            except (TypeError, ValueError):
                return ids.astype(str)

        def save_var_npy(var_tensor, path):
            var_np = tensor_to_numpy(var_tensor, dtype=np.float32)  # H W C
            if var_np.ndim == 3:
                var_np = np.transpose(var_np, (2, 0, 1))  # C H W
            np.save(path, var_np)

        def to_homogeneous_pose(poses):
            if poses.shape[-2:] == (4, 4):
                return poses
            bottom = np.zeros((*poses.shape[:-2], 1, 4), dtype=poses.dtype)
            bottom[..., 0, 3] = 1.0
            return np.concatenate([poses, bottom], axis=-2)

        def relative_source_poses():
            target_w2c = tensor_to_numpy(batch["tar"]["w2c"], dtype=np.float32, squeeze_batch=True)
            source_c2w = tensor_to_numpy(batch["src"]["c2w"], dtype=np.float32, squeeze_batch=True)
            rel_poses = to_homogeneous_pose(target_w2c) @ to_homogeneous_pose(source_c2w)
            return rel_poses[..., :3, :].astype(np.float32)

        save_rgb_png(val_results["tar_rgb"], os.path.join(image_dir, "gt_color.png"))
        save_rgb_png(val_results["render"], os.path.join(image_dir, "color.png"))
        save_var_npy(val_results["tar_var"], os.path.join(image_dir, "tgt_uncer.npy"))
        save_var_npy(val_results["src_var"], os.path.join(image_dir, "src_uncer.npy"))

        np.savez(
            os.path.join(image_dir, "metadata.npz"),
            id=ids_to_numpy(batch["tar"]["id_"]),
            refs=ids_to_numpy(batch["src"]["id_"]),
            K=tensor_to_numpy(batch["tar"]["Ks"], dtype=np.float32, squeeze_batch=True),
            poses=relative_source_poses(),
        )
   
   
    def validation_step(self, batch, batch_nb, dataloader_idx=0):
        is_train_sample_visualization = dataloader_idx == 1
        batch_size = self.hparams['val.batch_size']
        target_id = self._single_validation_id(batch['tar']['id_'])
        scene = batch['scene'][0]
        H = self.hparams["dataset.picH"]
        W = self.hparams["dataset.picW"]

        num_src    = batch["src"]["rgb"].shape[1]
        batch_size = self.hparams["val.batch_size"]
        chunk_size = self.hparams["val.chunk_size"]
        chunk_size = (chunk_size // 9) * 9
        pose = batch["tar"]["c2w"]
        
        src_rgb_maps =  batch["src"]["rgb"] # B NV H W 3
        src_rgb_maps = rearrange(src_rgb_maps, "B NV (H W) DimRGB -> (B NV) DimRGB H W", H=H)
        src_feat_maps = self.featExtractor(src_rgb_maps)  # (B NV) C(128) H/f_s W/f_s
        src_rgb_maps = rearrange(src_rgb_maps, "(B NV) DimRGB H W -> B NV DimRGB H W",B=batch_size)
        src_feat_maps = rearrange(src_feat_maps, "(B NV) C Hf Wf -> B NV C Hf Wf", B=batch_size)
        
        
        tar_rgb = batch["tar"]["rgb"]
        tar_var = self.tarVarExtractor(batch['tar']['dino'])

        rays_idx = repeat(
            torch.arange(H * W, device=self.device),
            "HW -> B HW",
            B=batch_size,
        ).long()
        
        chunks = torch.split(rays_idx, chunk_size, dim=1)
        forward_inputs={
            'src_feat_maps': src_feat_maps,
            'src_rgb_maps': src_rgb_maps,
            'img_idx': batch_nb,
            'tar_K': batch["tar"]["Ks"],
            'tar_w2c':batch["tar"]["w2c"],
            'tar_c2w':batch["tar"]["c2w"],
            'src_w2c':batch["src"]["w2c"],
            'src_c2w':batch["src"]["c2w"],
            'src_Ks':batch["src"]["Ks"],
        }
        
        
        val_results = {}
        render_stack, src_var_stack = [], []
        depth_stack = []
        for ray_idx in chunks:
            ray_infos = torch.gather(
                batch["tar"]["ray_info"],
                index=repeat(ray_idx, "B Chunk -> B Chunk Dim2", Dim2=2),
                dim=1,
            )
            directions = torch.gather(
                batch["tar"]["direction"],
                index=repeat(ray_idx, "B Chunk -> B Chunk Dim3", Dim3=3),
                dim=1,
            )
            rays_o, rays_d = ray_utils.get_batch_rays(
                directions, pose
            )  # both (B,chunk,3)

            rays = torch.cat([rays_o, rays_d, ray_infos], -1)  # (B chunk 8)
            forward_inputs['rays'] = rays
            
            results = self.forward(forward_inputs)
            render_stack.append(results["render"])
            src_var_stack.append(results["src_var"])
            depth_stack.append(results["depth"])
            
        render_stack = torch.cat(render_stack, dim=-1)# (B ,C, H*W)
        src_var_stack = torch.cat(src_var_stack, dim=-1)
        depth_stack = torch.cat(depth_stack, dim=-1)
        
        val_results["depth"] = rearrange(depth_stack, "B C (H W) -> B H W C", H=H, W=W).squeeze(0) # H W C
        val_results["render"] = rearrange(render_stack, "B C (H W) -> B H W C", H=H, W=W).squeeze(0) # H W C
        val_results["src_var"] = rearrange(src_var_stack, "B C (H W) -> B H W C", H=H, W=W).squeeze(0)
        val_results["tar_rgb"] = rearrange(tar_rgb,"B (H W) Dim3 -> B H W Dim3",H=H,W=W).squeeze(0)  
        val_results["tar_var"] = rearrange(tar_var, "B H W C -> B H W C").squeeze(0)
        val_results['var'] = val_results['src_var'] + val_results["tar_var"]
        val_results['src_rgbs'], val_results['src_feats'] = [], []
        for nv in range(num_src):
            rgb = src_rgb_maps[:,nv,:,:,:].squeeze(0)  # 3 H W
            feat = src_feat_maps[:,nv,:,:,:].squeeze(0)  # C H W
            val_results['src_rgbs'] += [rearrange(rgb, "DimRGB H W -> H W DimRGB")]
            val_results['src_feats'] += [feat]

        with torch.no_grad():
            if (
                self.hparams["mode"] == "eval"
                and self.hparams.get("val.disp.local_save_dir")
                and not is_train_sample_visualization
            ):
                eval_scene = batch['scene'][0]
                self._save_eval_local_results(
                    val_results=val_results,
                    batch=batch,
                    scene=eval_scene,
                    image_id=target_id,
                )

            scene = batch['scene'][0]
            if is_train_sample_visualization:
                prefix = f"train_sample/{scene.split(':', 1)[0]}"
            else:
                prefix = (
                    f"{scene}"
                    if self._uses_display_scene_sampling() and not self.hparams.get("val.disp.all_targets", False)
                    else f"{scene}[{target_id}]"
                )

            render_metrics = None
            if not is_train_sample_visualization:
                render_metrics = eval_image_metrics(val_results["tar_rgb"], val_results["render"])
                if self.hparams["mode"] == "eval" and self.hparams.get("val.disp.local_save_dir"):
                    self._record_eval_metrics(scene, target_id, render_metrics)

            if self.hparams["mode"] == "train" and not self.hparams["debug"]:
                target_caption = None
                if is_train_sample_visualization:
                    target_caption = f"scene: {scene}\nglobal_step: {self.trainer.global_step}"
                if self._should_log_static_validation_images(is_train_sample_visualization):
                    self.log_image(
                        f"{prefix}/viz/GT-target",
                        [val_results["tar_rgb"]],
                        captions=[target_caption],
                    )
                    self.log_image(f"{prefix}/viz/GT-src", val_results['src_rgbs'])
                    if not is_train_sample_visualization and self.hparams["mode"] == "train":
                        self._logged_validation_static_images_this_epoch = True
                self.log_image(
                    f"{prefix}/viz/render",
                    [val_results["render"]],
                    captions=[self._format_metrics_caption(render_metrics)],
                )

                uncertainty_maps = {
                    "tgt": val_results["tar_var"],
                    "src": val_results["src_var"],
                    "both": val_results["var"],
                }
                self.log_image(
                    f"{prefix}/viz/inverse-depth",
                    [viz_utils.get_inverse_depth_img(val_results["depth"])],
                    captions=["inverse-depth"],
                )
                uncertainty_names = list(uncertainty_maps.keys())
                self.log_image(
                    f"{prefix}/viz/uncertainty",
                    viz_utils.get_uncertainty_images(uncertainty_maps),
                    captions=[f"{name} uncertainty" for name in uncertainty_names],
                )
                self.log_image(
                    f"{prefix}/viz/uncertainty-histogram",
                    viz_utils.get_uncertainty_histogram_images(uncertainty_maps),
                    captions=[f"{name} uncertainty histogram" for name in uncertainty_names],
                )
                src_var_psnr_curve = viz_utils.compute_src_var_masked_psnr_curve(
                    render=val_results["render"],
                    gt=val_results["tar_rgb"],
                    src_var=val_results["src_var"],
                )
                self.log_image(
                    f"{prefix}/viz/src-var-masked-psnr",
                    [
                        viz_utils.get_src_var_masked_psnr_curve_image(
                            src_var_psnr_curve,
                            render=val_results["render"],
                            src_var=val_results["src_var"],
                        )
                    ],
                    captions=["src_var lowest-quantile masked PSNR"],
                )

            if is_train_sample_visualization:
                return

            for name, value in render_metrics.items():
                self.log(
                    f"val/{name}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    batch_size=batch_size,
                    add_dataloader_idx=False,
                )
            
            
    def _format_metrics_caption(self, metrics):
        if not metrics:
            return None
        return " | ".join(f"{name}: {value:.4f}" for name, value in metrics.items())


    def log_image(self,title:str,images:list,captions=None):
        """img: H W C """
        if captions is None:
            captions = [None] * len(images)
        if len(captions) != len(images):
            raise ValueError(f"Expected {len(images)} caption(s), got {len(captions)}.")

        wandb_imgs=[]
        # print(f"Logging {title} to wandb")
        for image, caption in zip(images, captions):
            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().numpy()
            # print(image.shape)
            if caption is None:
                wandb_imgs.append(wandb.Image(image))
            else:
                wandb_imgs.append(wandb.Image(image, caption=caption))
        self.logger.experiment.log({title: wandb_imgs},step=self.trainer.global_step)
        
        
    def log_lrs(self, batch_size):
        optimizer = self.trainer.optimizers[0]
        for group in optimizer.param_groups:
            name = group.get("name", "unnamed")
            self.log(f"lr/{name}", group["lr"], batch_size=batch_size)
