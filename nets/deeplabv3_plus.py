import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.mobilenetv2 import mobilenetv2


def _make_original_mobilenetv2(pretrained=False):
    """创建原始 MobileNetV2 (标准 depthwise conv, 无 SplitAttention)"""
    import math
    BatchNorm2d = nn.BatchNorm2d

    def _conv_bn(inp, oup, stride):
        return nn.Sequential(
            nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
            BatchNorm2d(oup),
            nn.ReLU6(inplace=True)
        )

    class _InvertedResidual(nn.Module):
        def __init__(self, inp, oup, stride, expand_ratio):
            super(_InvertedResidual, self).__init__()
            self.stride = stride
            hidden_dim = round(inp * expand_ratio)
            self.use_res_connect = stride == 1 and inp == oup
            if expand_ratio == 1:
                self.conv = nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    BatchNorm2d(oup),
                )
            else:
                self.conv = nn.Sequential(
                    nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                    BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                    BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    BatchNorm2d(oup),
                )
        def forward(self, x):
            if self.use_res_connect:
                return x + self.conv(x)
            return self.conv(x)

    input_channel = 32
    interverted_residual_setting = [
        [1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
        [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1],
    ]
    features = [_conv_bn(3, input_channel, 2)]
    for t, c, n, s in interverted_residual_setting:
        output_channel = c
        for i in range(n):
            stride = s if i == 0 else 1
            features.append(_InvertedResidual(input_channel, output_channel, stride, expand_ratio=t))
            input_channel = output_channel
    # conv_1x1_bn: 320 -> 1280
    last_channel = 1280
    features.append(nn.Sequential(
        nn.Conv2d(input_channel, last_channel, 1, 1, 0, bias=False),
        BatchNorm2d(last_channel),
        nn.ReLU6(inplace=True)
    ))
    features = nn.Sequential(*features)

    # 初始化权重
    for m in features.modules():
        if isinstance(m, nn.Conv2d):
            n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            m.weight.data.normal_(0, math.sqrt(2. / n))
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return features


# ===================== 公共模块 =====================
class AAFConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(AAFConv, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)


class DenseASPPBlock(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super(DenseASPPBlock, self).__init__()
        self.dilate1 = nn.Conv2d(in_channels, growth_rate, 3, padding=3, dilation=3)
        self.dilate2 = nn.Conv2d(growth_rate, growth_rate, 3, padding=6, dilation=6)
        self.dilate3 = nn.Conv2d(growth_rate, growth_rate, 3, padding=12, dilation=12)

    def forward(self, x):
        x1 = self.dilate1(x)
        x2 = self.dilate2(x1)
        x3 = self.dilate3(x2)
        return torch.cat([x, x1, x2, x3], dim=1)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        att_c = self.channel(x)
        x = x * att_c
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        att_s = self.spatial(torch.cat([avg_out, max_out], dim=1))
        return x * att_s


# ===================== 原始 SP 模块 (Global Avg Pool) =====================
class SPModuleSimple(nn.Module):
    """原始 SP 模块: 全局平均池化 + 1x1 卷积"""
    def __init__(self, in_channels, out_channels):
        super(SPModuleSimple, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        h, w = x.shape[2:]
        out = self.conv(self.pool(x))
        return F.interpolate(out, size=(h, w), mode='bilinear', align_corners=True)


# ===================== 改进 SP 模块 (Strip Pooling) =====================
class SPModule(nn.Module):
    """Strip Pooling Module - 水平和垂直条带池化"""
    def __init__(self, in_channels, out_channels):
        super(SPModule, self).__init__()
        self.h_pool = nn.AdaptiveAvgPool2d((1, None))
        self.h_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.v_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.v_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        h, w = x.shape[2:]
        x_h = self.h_conv(self.h_pool(x))
        x_h = F.interpolate(x_h, size=(h, w), mode='bilinear', align_corners=True)
        x_v = self.v_conv(self.v_pool(x))
        x_v = F.interpolate(x_v, size=(h, w), mode='bilinear', align_corners=True)
        att = self.fuse(x_h + x_v)
        return x_h * att + x_v * (1 - att)


# ===================== DeepLab 模型 =====================
class DeepLab(nn.Module):
    def __init__(self, num_classes=2, backbone='mobilenet', downsample_factor=16, pretrained=False):
        super(DeepLab, self).__init__()
        self.backbone_name = backbone

        if backbone == 'xception':
            # ===================== 原始 DeepLabV3+ =====================
            # 使用标准 MobileNetV2 (无 SplitAttention) + 简单 SP (全局池化)
            self.backbone = _make_original_mobilenetv2(pretrained=pretrained)[:-1]

            self.low_level_conv = nn.Sequential(
                nn.Conv2d(24, 48, 1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True)
            )

            self.aaf = AAFConv(320, 256)
            self.dense_aspp = DenseASPPBlock(256, 64)
            self.sp = SPModuleSimple(256, 64)  # 原始简单 SP

            self.project = nn.Sequential(
                nn.Conv2d(512, 256, kernel_size=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )

            self.cbam = CBAM(48)

            self.decoder = nn.Sequential(
                nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )

            self.cls = nn.Conv2d(256, num_classes, 1)

        else:
            # ===================== 改进 DeepLabV3+ (Ours) =====================
            # MobileNetV2 + SplitAttention + Strip Pooling + CBAM
            self.backbone = mobilenetv2(pretrained=pretrained).features[:-1]

            self.low_level_conv = nn.Sequential(
                nn.Conv2d(24, 48, 1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True)
            )

            self.aaf = AAFConv(320, 256)
            self.dense_aspp = DenseASPPBlock(256, 64)
            self.sp = SPModule(256, 64)  # 改进 Strip Pooling

            self.project = nn.Sequential(
                nn.Conv2d(512, 256, kernel_size=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )

            self.cbam = CBAM(48)

            self.decoder = nn.Sequential(
                nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )

            self.cls = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        h, w = x.size(2), x.size(3)

        low_feat = self.backbone[:4](x)
        x = self.backbone[4:](low_feat)

        x = self.aaf(x)
        x = torch.cat([self.dense_aspp(x), self.sp(x)], dim=1)
        x = self.project(x)

        low_feat = self.cbam(self.low_level_conv(low_feat))
        x = F.interpolate(x, size=low_feat.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, low_feat], dim=1)

        x = self.decoder(x)
        x = self.cls(x)

        return F.interpolate(x, size=(h, w), mode='bilinear', align_corners=True)
