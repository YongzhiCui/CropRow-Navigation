import torch
import torch.nn as nn
import torch.nn.functional as F


#-----------------------------------------#
#   SP-UNet Encoder using ResNet34
#-----------------------------------------#
class ResNet34Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNet34Encoder, self).__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT) if pretrained else models.resnet34(
            weights=None)

        # 提取各层特征
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1  # 输出通道数 64
        self.layer2 = resnet.layer2  # 输出通道数 128
        self.layer3 = resnet.layer3  # 输出通道数 256
        self.layer4 = resnet.layer4  # 输出通道数 512

    def forward(self, x):
        skip1 = self.layer0(x)  # 输出尺寸缩小 4 倍
        skip2 = self.layer1(skip1)  # 输出尺寸缩小 4 倍
        skip3 = self.layer2(skip2)  # 输出尺寸缩小 8 倍
        skip4 = self.layer3(skip3)  # 输出尺寸缩小 16 倍
        x = self.layer4(skip4)  # 输出尺寸缩小 32 倍
        return [skip1, skip2, skip3, skip4, x]

#-----------------------------------------#
#   SP-UNet Decoder Block
#-----------------------------------------#
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DecoderBlock, self).__init__()
        # 上采样层
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # 卷积层
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        # 上采样
        x = self.up(x)
        # 确保尺寸匹配
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            skip = F.interpolate(skip, size=x.size()[2:], mode='bilinear', align_corners=True)
        # 拼接
        x = torch.cat([x, skip], dim=1)
        # 卷积
        x = self.conv(x)
        return x
#-----------------------------------------#
#   SP-UNet with FPN and ResNet34 Encoder
#-----------------------------------------#
class SPUNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, fpn_size=(512, 512)):
        super(SPUNet, self).__init__()
        self.encoder = ResNet34Encoder(pretrained=pretrained)  # 编码器

        # 定义解码器模块
        self.decoder5 = DecoderBlock(in_channels=512, out_channels=256)
        self.decoder4 = DecoderBlock(in_channels=256, out_channels=128)
        self.decoder3 = DecoderBlock(in_channels=128, out_channels=64)
        self.decoder2 = DecoderBlock(in_channels=64, out_channels=64)
        self.decoder1 = DecoderBlock(in_channels=64, out_channels=64)

        # 1x1 卷积调整跳跃连接的通道数
        self.skip1_conv = nn.Conv2d(128, 256, kernel_size=1)

        # 最终卷积
        self.final_conv = nn.Sequential(
            nn.Conv2d(256 + 256, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

        self.fpn_size = fpn_size

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        # 编码器前向传播
        features = self.encoder(x)
        skip1, skip2, skip3, skip4, x = features  # 跳跃连接

        # 解码器前向传播
        d5 = self.decoder5(x, skip4)
        d4 = self.decoder4(d5, skip3)
        d3 = self.decoder3(d4, skip2)
        d2 = self.decoder2(d3, skip1)

        # 调整跳跃连接的通道数
        skip1 = self.skip1_conv(skip1)

        # 打印尺寸以调试
        print(f"d2 size: {d2.size()}, skip1 size: {skip1.size()}")

        # 确保尺寸匹配
        if d2.size(2) != skip1.size(2) or d2.size(3) != skip1.size(3):
            skip1 = F.interpolate(skip1, size=d2.size()[2:], mode='bilinear', align_corners=True)

        # 拼接
        x = torch.cat([d2, skip1], dim=1)

        # 最终卷积
        output = self.final_conv(x)

        return output