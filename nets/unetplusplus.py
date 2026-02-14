import torch
import torch.nn as nn

from nets.resnet import resnet50
from nets.vgg import VGG16
from nets.attention import SEBlock
from nets.attention_pp import CBAM  # 或者 from nets.cbam_pp import CBAM


class NestedUnetUp(nn.Module):
    """ U-Net++ 上采样模块，支持密集跳跃连接 """

    def __init__(self, in_size, out_size, depth):
        super(NestedUnetUp, self).__init__()
        self.depth = depth  # 记录该层在 U-Net++ 中的深度
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_size)  # 添加 SE 模块
        self.cbam = CBAM(out_size)  # 添加 CBAM 模块

    def forward(self, *inputs):
        """
        inputs 是多个特征图，代表该解码层与多个编码层的连接
        """
        outputs = torch.cat([self.up(inp) for inp in inputs], 1)  # 连接所有输入
        outputs = self.conv1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.relu(outputs)
        outputs = self.se(outputs)  # 应用 SE 模块
        outputs = self.cbam(outputs)  # 应用 CBAM 模块
        return outputs


class UnetPlusPlus(nn.Module):
    """ U-Net++ (Nested U-Net) 结构 """

    def __init__(self, num_classes=21, pretrained=False, backbone='vgg'):
        super(UnetPlusPlus, self).__init__()
        if backbone == 'vgg':
            self.encoder = VGG16(pretrained=pretrained)
            in_filters = [192, 384, 768, 1024]
        elif backbone == "resnet50":
            self.encoder = resnet50(pretrained=pretrained)
            in_filters = [192, 512, 1024, 3072]
        else:
            raise ValueError('Unsupported backbone - `{}`, Use vgg, resnet50.'.format(backbone))
        out_filters = [64, 128, 256, 512]

        # 定义 U-Net++ 结构中的多级解码
        self.up1_0 = NestedUnetUp(in_filters[0], out_filters[0], depth=0)
        self.up2_0 = NestedUnetUp(in_filters[1], out_filters[1], depth=0)
        self.up3_0 = NestedUnetUp(in_filters[2], out_filters[2], depth=0)
        self.up4_0 = NestedUnetUp(in_filters[3], out_filters[3], depth=0)

        self.up1_1 = NestedUnetUp(out_filters[0] * 2, out_filters[0], depth=1)
        self.up2_1 = NestedUnetUp(out_filters[1] * 2, out_filters[1], depth=1)
        self.up3_1 = NestedUnetUp(out_filters[2] * 2, out_filters[2], depth=1)

        self.up1_2 = NestedUnetUp(out_filters[0] * 3, out_filters[0], depth=2)
        self.up2_2 = NestedUnetUp(out_filters[1] * 3, out_filters[1], depth=2)

        self.up1_3 = NestedUnetUp(out_filters[0] * 4, out_filters[0], depth=3)

        self.final = nn.Conv2d(out_filters[0], num_classes, kernel_size=1)

    def forward(self, inputs):
        """ 前向传播，构建 U-Net++ 结构 """
        feat1, feat2, feat3, feat4, feat5 = self.encoder.forward(inputs)

        x0_0 = feat1
        x1_0 = self.up2_0(feat2, feat3)
        x2_0 = self.up3_0(feat3, feat4)
        x3_0 = self.up4_0(feat4, feat5)

        x0_1 = self.up1_1(x0_0, x1_0)
        x1_1 = self.up2_1(x1_0, x2_0)
        x2_1 = self.up3_1(x2_0, x3_0)

        x0_2 = self.up1_2(x0_0, x0_1, x1_1)
        x1_2 = self.up2_2(x1_0, x1_1, x2_1)

        x0_3 = self.up1_3(x0_0, x0_1, x0_2, x1_2)

        final = self.final(x0_3)

        return final


    def freeze_backbone(self):
        """ 冻结骨干网络，防止其参与训练 """
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """ 解除冻结骨干网络，使其可以训练 """
        for param in self.encoder.parameters():
            param.requires_grad = True
