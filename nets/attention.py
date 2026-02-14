import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    """ Squeeze-and-Excitation (SE) 通道注意力机制 """
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, channels, _, _ = x.size()
        y = self.global_avg_pool(x).view(batch, channels)  # (B, C, 1, 1) -> (B, C)
        y = self.fc(y).view(batch, channels, 1, 1)  # (B, C) -> (B, C, 1, 1)
        return x * y  # 通道注意力加权


class ChannelAttention(nn.Module):
    """ CBAM 的通道注意力 """
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """ CBAM 的空间注意力 """
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """ CBAM 注意力机制 """
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_planes, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)  # 先进行通道注意力
        x = x * self.spatial_attention(x)  # 再进行空间注意力
        return x


class SECBAM(nn.Module):
    """ 结合 SE 和 CBAM，获得更强的注意力机制 """
    def __init__(self, in_planes, reduction=16, kernel_size=7):
        super(SECBAM, self).__init__()
        self.se_block = SEBlock(in_planes, reduction)
        self.cbam = CBAM(in_planes, ratio=reduction, kernel_size=kernel_size)

    def forward(self, x):
        x = self.se_block(x)  # 先进行 SE 通道注意力
        x = self.cbam(x)      # 再进行 CBAM 通道 + 空间注意力
        return x


# 确保在其他文件调用时不会出错
__all__ = ['SEBlock', 'CBAM', 'SECBAM']


