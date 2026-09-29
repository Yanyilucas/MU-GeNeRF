import math

from torch import nn


class DinoVarExtractor(nn.Module):
    def __init__(
        self,
        UpsampleH,
        UpsampleW,
        dino_dim=384,
        var_dim=3,
        variance_init=0.05,
    ):
        super().__init__()
        if variance_init <= 0:
            raise ValueError("variance_init must be positive.")
        self.UpsampleH = UpsampleH
        self.UpsampleW = UpsampleW
        self.convnet = nn.Sequential(
            nn.Conv2d(dino_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, var_dim, kernel_size=1),
            nn.Softplus()  # Ensure positive outputs
        )
        output_layer = self.convnet[-2]
        nn.init.zeros_(output_layer.weight)
        nn.init.constant_(output_layer.bias, math.log(math.expm1(variance_init)))

    def forward(self, x):
        """
        x: B H W C (DINO features)
        return: B H W var_dim (positive uncertainty map)
        """
        x = x.permute(0, 3, 1, 2)  # B C H W
        out = self.convnet(x)          # B var_dim H W
        upout = nn.UpsamplingBilinear2d(size=(self.UpsampleH, self.UpsampleW))(out)
        return upout.permute(0, 2, 3, 1) + 1.0e-6  # B H W var_dim
