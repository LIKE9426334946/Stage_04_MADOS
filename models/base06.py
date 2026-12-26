"""base04 的对照模型，仅将解码器 MSTB 中的 BatchNorm 换为 GroupNorm。"""

import math

from torch import nn

from .base04 import BaseModel_04


def use_mstb_group_norm(model: BaseModel_04) -> None:
    """只替换四个 MSTB 的归一化层，保留 ResNet-18 编码器的 BatchNorm。"""
    for block in (model.mstb1, model.mstb2, model.mstb3, model.mstb4):
        channels = block.bn1.num_features
        # 默认 128 通道分 8 组。自定义宽度时保证组数整除通道数。
        groups = math.gcd(8, channels)
        block.bn1 = nn.GroupNorm(groups, channels)
        block.bn2 = nn.GroupNorm(groups, channels)


class BaseModel_06(BaseModel_04):
    def __init__(self, in_channels=3, out_channels=1, *, decoder_channels=128, heads=4):
        super().__init__(in_channels, out_channels, decoder_channels=decoder_channels, heads=heads)
        use_mstb_group_norm(self)
