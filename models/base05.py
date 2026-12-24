"""在 base04 的 ResNet-18 编码器之前增加两层光谱滑动卷积。"""

from torch import Tensor, nn

from .base04 import BaseModel_04


class SpectralSlidingConv(nn.Module):
    """对每个像素的光谱向量先滑动 7 个波段的窗口，再滑动 3 个波段的窗口。"""

    def __init__(self):
        super().__init__()
        # 将波段轴作为 Conv3d 的深度轴。空间核为 1×1，同一组权重在各波段位置共享。
        self.conv7 = nn.Conv3d(
            1, 1, kernel_size=(7, 1, 1), stride=1, padding=(3, 0, 0), bias=False
        )
        self.activation = nn.GELU()
        self.conv3 = nn.Conv3d(
            1, 1, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0), bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        bands = x.unsqueeze(1)                  # [B, C, H, W] -> [B, 1, C, H, W]
        bands = self.activation(self.conv7(bands))
        bands = self.conv3(bands)               # 两次沿波段轴补零，C、H、W 均保持不变
        return x + bands.squeeze(1)             # 保留原始波段，叠加邻近波段的信息


class BaseModel_05(BaseModel_04):
    """在输入波段仍按波长排列时融合光谱信息，沿用 base04 的编码器和解码器。"""

    def __init__(self, in_channels=3, out_channels=1, *, decoder_channels=128, heads=4):
        super().__init__(in_channels, out_channels, decoder_channels=decoder_channels, heads=heads)
        self.spectral = SpectralSlidingConv()

    def forward(self, image: Tensor) -> Tensor:
        # MADOS 的 11 个波段已在 Dataset 中分别标准化。
        return super().forward(self.spectral(image))
