import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
import math

PI = math.pi

from .utils import grid_sample_2d ,grid_sample_3d
from .utils import camera as cam
from .attention import LocalFeatureTransformer

# from .utils import ResidualBlock
class ViewTokenNetwork(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_parameter("view_token", nn.Parameter(torch.randn([1, dim])))

    def forward(self, x):
        return torch.ones([len(x), 1]).type_as(x) * self.view_token


class PositionEncoding(nn.Module):
    def __init__(self, L=10):
        super().__init__()
        self.L = L
        self.augmented = rearrange(
            (PI * 2 ** torch.arange(-1, self.L - 1)), "L -> L 1 1 1"
        )

    def forward(self, x):
        sin_term = torch.sin(
            self.augmented.type_as(x) * rearrange(x, "RN SN Dim -> 1 RN SN Dim")
        )
        cos_term = torch.cos(
            self.augmented.type_as(x) * rearrange(x, "RN SN Dim -> 1 RN SN Dim")
        )
        sin_cos_term = torch.stack([sin_term, cos_term])

        sin_cos_term = rearrange(
            sin_cos_term, "Num2 L RN SN Dim -> (RN SN) (L Num2 Dim)"
        )
        return sin_cos_term
            
class Decoder(nn.Module):
    def __init__(self,hparams):
        super().__init__()
        self.D = hparams["nerf.D"]
        self.W = hparams["nerf.W"]
        self.skip = hparams["nerf.skip"]
        self.feat_dim = hparams["model.feat_dim"]
        self.xyz_L = hparams["nerf.N_emb_xyz"]
        self.dir_L = hparams["nerf.N_emb_dir"]
        self.in_channel_xyz = self.xyz_L*6+3
        self.in_channel_dir = self.dir_L*6+3
        
        for i in range(self.D):
            if i == 0:
                layer = nn.Linear(self.in_channel_xyz, self.W)
            elif i in self.skip:
                layer = nn.Linear(self.W + self.in_channel_xyz, self.W)
            else:
                layer = nn.Linear(self.W, self.W)
            layer = nn.Sequential(layer, nn.ReLU(True))
            setattr(self, f"xyz_encoding_{i+1}", layer)
        self.xyz_encoding_final = nn.Linear(self.W, self.W)
        self.share_sigma = nn.Sequential(nn.Linear(self.W, 1), nn.Softplus())
        self.feat_share_layer = nn.Linear(self.W,self.feat_dim)
        
    def positional_encoding(self, inputs, L):  # [B,...,N]
        # coarse-to-fine: smoothly mask positional encoding for BARF
        shape = inputs.shape  # [B RNSN 3]
        freq = (
            2 ** torch.arange(L, dtype=torch.float32, device=inputs.device) * torch.pi
        )  # [L]
        spectrum = inputs[..., None] * freq  # [B,...,N,L]
        sin, cos = spectrum.sin(), spectrum.cos()  # [B,...,N,L]
        input_enc = torch.stack([sin, cos], dim=-2)  # [B,...,N,2,L]
        input_enc = input_enc.view(*shape[:-1], -1)  # [B,...,2NL]
        input_enc = torch.cat([inputs, input_enc], -1)
        return input_enc
    
    def encoding_xd(self, inputs):
        input_xyz_ = inputs["input_xyz"]
        B, RN, SN,_= input_xyz_.shape
        input_xyz_ = rearrange(input_xyz_, "B RN SN DimX -> B (RN SN) DimX")
        xyz_ = self.positional_encoding(input_xyz_,self.xyz_L)
        input_dir_ = inputs["input_dir"]
        dir_ = self.positional_encoding(input_dir_,self.dir_L)
        xd=torch.cat([xyz_, dir_], -1) # B (RN SN) (DimX+DimD)
        return rearrange(xd, "B (RN SN) DimX -> (B RN) SN DimX", RN=RN, SN=SN)
        
    
    def forward(self, inputs):
        input_xyz_ = rearrange(inputs["input_xyz"], "B RN SN DimX -> B (RN SN) DimX")
        input_xyz_ = self.positional_encoding(input_xyz_,self.xyz_L)
        xyz_ = input_xyz_
        for i in range(self.D):
            if i in self.skip:
                xyz_ = torch.cat([input_xyz_,xyz_], -1)
            xyz_ = getattr(self, f"xyz_encoding_{i+1}")(xyz_)
        xyz_ = self.xyz_encoding_final(xyz_)
        feat_ = self.feat_share_layer(xyz_)
        return feat_

class RayTransformer(nn.Module):
    def __init__(self, hparams):
        super().__init__()
        self.hparams = hparams
        self.options()
        self.params()

    def options(self):
        self.detach_feat=self.hparams["raytrans.detach_feat"]

    def params(self):
        # const
        self.PE_d_hid   =   self.hparams["raytrans.PE_d_hid"]
        self.hidden_dim =   self.hparams["model.hidden_dim"]
        self.feat_dim   =   self.hparams["model.feat_dim"]
        self.output_dim =   self.hparams["model.feat_dim"]
        self.var_dim    =   self.hparams["model.var_dim"]
        self.mean_dim   =   self.hparams["model.mean_dim"]
        self.mlpdim_in  = 2 * self.feat_dim + self.PE_d_hid
        self.source_variance_init = self.hparams["model.source_variance_init"]
        if self.source_variance_init <= 0:
            raise ValueError("model.source_variance_init must be positive.")
 
 
        # paramters
        self.softmax = nn.Softmax(dim=-2)
        self.relu = nn.ReLU(inplace=True)
        self.fuse_layer = nn.Linear(self.feat_dim + 3, self.feat_dim)
        self.RadianceToken = ViewTokenNetwork(dim=self.mlpdim_in)
        
        self.div_term = torch.exp((
                torch.arange(0, self.PE_d_hid, 2, dtype=torch.float)
                * -(math.log(10000.0) / self.PE_d_hid))
        )
        
        self.decoder = Decoder(self.hparams)

        self.mean_mlp = nn.Sequential(
            nn.Linear(self.mlpdim_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.mean_dim),
            nn.Sigmoid()  # Limit output range to [0, 1]
        )

        self.var_mlp = nn.Sequential(
            nn.Linear(self.mlpdim_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.var_dim),
            nn.Softplus(),  # Ensure non-negative variance
        )
        variance_output_layer = self.var_mlp[-2]
        nn.init.zeros_(variance_output_layer.weight)
        nn.init.constant_(
            variance_output_layer.bias,
            math.log(math.expm1(self.source_variance_init)),
        )

        self.linear_radianceweight_1_softmax = nn.Sequential(
            nn.Linear(self.feat_dim+3, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 1),
        )

        self.density_view_transformer = LocalFeatureTransformer(
            d_model=self.output_dim,
            nhead=8,
            layer_names=["self"],
            attention="linear",
            tag="view",
        )

        self.ray_decoder = LocalFeatureTransformer(
            d_model=self.mlpdim_in ,
            nhead=1,
            layer_names=["cross"],
            attention="full",
            tag="render",
        )

        self.density_ray_transformer = LocalFeatureTransformer(
            d_model=self.mlpdim_in,
            nhead=8,
            layer_names=["self"],
            attention="full",
            tag="ray",
        )

    def order_posenc(self, z_vals):
        """
        :param d_model: dimension of the model
        :param length: length of positions
        :return: length*d_model position matrix
        """
        if self.PE_d_hid % 2 != 0:
            raise ValueError(
                "Cannot use sin/cos positional encoding with "
                "odd dim (got dim={:d})".format(self.PE_d_hid)
            )
        pe = torch.zeros(z_vals.shape[0], z_vals.shape[1], self.PE_d_hid).to(
            z_vals.device
        )
        position = z_vals.unsqueeze(-1)
        pe[:, :, 0::2] = torch.sin(position.float() * self.div_term.to(z_vals.device))
        pe[:, :, 1::2] = torch.cos(position.float() * self.div_term.to(z_vals.device))
        return pe

    def get_attn_mask(self, num_points):
        mask = (
            torch.triu(torch.ones(1, num_points + 1, num_points + 1)) == 1
        ).transpose(1, 2)
        return mask

    def get_dir_relative(self, point3D, inputs):
        vector_1 = point3D - repeat(
            inputs["tar_c2w"][:, :3, -1], "B DimX -> B 1 1 DimX"
        )
        vector_1 = repeat(vector_1, "B RN SN DimX -> B 1 RN SN DimX")
        vector_1 = vector_1 / torch.linalg.norm(vector_1, dim=-1, keepdim=True)

        vector_2 = point3D.unsqueeze(1) - repeat(
            inputs["src_c2w"][:, :, :3, -1], "B L DimX -> B L 1 1 DimX"
        )  # B L RN SN DimX
        vector_2 = vector_2 / torch.linalg.norm(vector_2, dim=-1, keepdim=True)

        dir_relative = vector_1 - vector_2
        dir_relative = dir_relative.float()

        dir_relative = rearrange(dir_relative, "B NV RN SN Dim3 -> B RN SN NV Dim3")
        return dir_relative

    def point_proj(self, point3D, inputs):
        points_in_pixel = []
        mask_valid_depth = []
        points_in_world = rearrange(point3D, "B RN SN DimX -> B (RN SN) DimX")
        #test : project tar-piexel to tar-pixel
        # Project points_in_world to target-pixel
        # point_in_tar_cam = cam.world2cam(points_in_world, inputs["tar_c2w"])             # (B, P, 3)
        # point_in_tar_pixel = cam.cam2img(point_in_tar_cam, inputs["tar_K"])              # (B, P, 3)

        # mask_valid_tar_depth = point_in_tar_pixel[..., 2] < 0                             # RUB: Z<0 means in front of the camera
        # point_in_tar_pixel = point_in_tar_pixel / point_in_tar_pixel[..., 2:3]           # Perspective division
        # __import__("ipdb").set_trace()

        for nv in range(self.NV):
            point_in_src = cam.world2cam(points_in_world, inputs["src_c2w"][:, nv, :, :])
            point_in_pixel = cam.cam2img(point_in_src, inputs["src_Ks"][:, nv, :, :])
            mask_valid_depth.append(point_in_pixel[..., 2] < 0)  # In RUB coordinates, the world lies along the -z axis
            point_in_pixel[..., :] /= point_in_pixel[..., 2:3]
            # __import__("ipdb").set_trace()
            u_norm = (point_in_pixel[..., 0] / (self.W - 1)) * 2 - 1
            u_norm *= -1  #! Flip the u-axis due to the camera coordinate convention
            v_norm = (point_in_pixel[..., 1] / (self.H - 1)) * 2 - 1
            points_in_pixel.append(torch.stack([u_norm, v_norm], dim=-1))
       
        points_in_pixel = torch.stack(points_in_pixel, dim=1)
        mask_valid_depth = torch.stack(mask_valid_depth, dim=1)
        return points_in_pixel, mask_valid_depth

    def img_sample(self, source_imgs, source_imgs_feat, points_in_pixel, mask_valid_depth):
        img_feat_sampled, mask = grid_sample_2d(
            rearrange(source_imgs_feat, "B NV C H W-> (B NV) C H W"),
            rearrange(
                points_in_pixel, "B NV  (RN SN) Dim2 -> (B NV) RN SN Dim2", RN=self.RN
            ),
        )

        img_rgb_sampled, _ = grid_sample_2d(
            rearrange(source_imgs, "B NV C H W -> (B NV) C H W"),
            rearrange(
                points_in_pixel, "B NV  (RN SN) Dim2 -> (B NV) RN SN Dim2", RN=self.RN
            ),
        )

        img_feat_sampled = rearrange(
            img_feat_sampled, "(B NV) C RN SN -> B NV C RN SN", B=self.B
        )
        img_rgb_sampled = rearrange(
            img_rgb_sampled, "(B NV) C RN SN -> B NV C RN SN", B=self.B
        )

        mask = rearrange(mask, "(B NV) RN SN -> B NV RN SN", B=self.B)
        mask = mask * rearrange(
            mask_valid_depth, "B NV (RN SN)->B NV RN SN ", RN=self.RN
        )
        return img_feat_sampled, img_rgb_sampled, mask

    def pre_gmm(self, x):
        mean = self.mean_mlp(x)
        variance_features = x.detach() if self.detach_feat else x
        var = self.var_mlp(variance_features) + 1.0e-6
        mean = rearrange(mean, "(B RN) SN C -> B C RN SN", B=self.B)
        var = rearrange(var, "(B RN) SN C -> B C RN SN", B=self.B)
        return mean, var

    def forward(self,inputs):
        z_vals = inputs["z_vals"]
        source_imgs = inputs["src_rgb_maps"]
        source_imgs_feat = inputs["src_feat_maps"]
        point3D = inputs["input_xyz"]
        
        dir_relative = self.get_dir_relative(point3D, inputs)
        
        self.B, self.NV, _, self.H, self.W = source_imgs.shape
        _, self.RN, self.SN, _ = point3D.shape
        
        # -------------- project sample-point to pixel -------------------#
        points_in_pixel, mask_valid_depth = self.point_proj(point3D, inputs)
        img_feat_sampled, img_rgb_sampled, mask = self.img_sample(
            source_imgs, source_imgs_feat, points_in_pixel, mask_valid_depth
        )

        x = rearrange(img_feat_sampled, "B NV C RN SN -> (B RN SN) NV C", B=self.B)
        
        target_feat = self.decoder(inputs)
        target_feat = target_feat.view(-1, target_feat.shape[-1])
            
        x = torch.cat((target_feat.unsqueeze(1), x), dim=1)  # B_RN_SN NV+1 C
        x = self.density_view_transformer(x)
        x1 = rearrange(x, "B_RN_SN NV C -> NV B_RN_SN C")
        x = x1[0]
        view_feature = x1[1:]
        view_feature = rearrange(
            view_feature,
            "NV (B RN SN) C -> B RN SN NV C",
            B=self.B,
            RN=self.RN,
            SN=self.SN,
        )

        x_weight = torch.cat([view_feature, dir_relative], axis=-1)
        x_weight = self.linear_radianceweight_1_softmax(x_weight)
        mask = rearrange(mask, "B NV RN SN -> B RN SN NV 1")

        if x_weight.dtype == torch.float32:
            x_weight[mask == 0] = -1e9
        else:
            x_weight[mask == 0] = -1e4
        weight = self.softmax(x_weight)

        
        radiance = (
            torch.cat((img_rgb_sampled, img_feat_sampled), dim=2)
            * rearrange(weight, "B RN SN L 1 -> B L 1 RN SN", B=self.B, RN=self.RN)
        ).sum(axis=1)

        radiance = rearrange(radiance, "B C RN SN -> (B RN) SN C")
        
        x = rearrange(x, "(B RN SN) C -> (B RN) SN C", RN=self.RN, B=self.B, SN=self.SN)
        attn_mask = self.get_attn_mask(self.SN).type_as(x)
        
        x = torch.cat(
            (
                x,
                self.fuse_layer(radiance),
                self.order_posenc(100 * z_vals.reshape(-1, z_vals.shape[-1])).type_as(x),
            ),
            dim=-1,
        )
        
        overall_mean, overall_var = self.pre_gmm(x)
        radiance_tokens = self.RadianceToken(x).unsqueeze(1)
        radiance = rearrange(radiance, "(B RN) SN C -> B C RN SN", B=self.B)
        x = torch.cat((radiance_tokens, x), dim=1)
        x = self.density_ray_transformer(x, mask0=attn_mask)  # occ trans
        x = self.ray_decoder(x[:, :1], x[:, 1:])
        weights = self.ray_decoder.atten_weight.squeeze(1).squeeze(-1)
        weights = rearrange(weights, "(B RN) SN -> B 1 RN SN", RN=self.RN)  # B 1 RN SN

        
        result = {}
        result["weights"]     = weights.squeeze(1)
        result['depth']       = (weights * z_vals.unsqueeze(1)).sum(axis=-1, keepdim=True).squeeze(-1)
        
        if self.hparams["raytrans.render_type"] == 'radiance':
            src_mean = radiance[:, :3, :, :]
        elif self.hparams["raytrans.render_type"] == 'render_mean':
            src_mean = overall_mean
        else:
            raise ValueError("render_type should be in default.yaml -radiance or -render_mean")
        
        result["render"]  = (weights * src_mean).sum(axis=-1, keepdim=True).squeeze(-1)
        result["src_var"] = (weights * (overall_var + src_mean * src_mean)).sum(axis=-1, keepdim=True).squeeze(-1)- \
            result["render"] * result["render"]
        
        return result
