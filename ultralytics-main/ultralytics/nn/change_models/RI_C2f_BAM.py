import torch
import torch.nn as nn
from ultralytics.nn.modules import CBAM

from torch.nn import init

import torch
import torch.nn as nn


class BAM(nn.Module):
    def __init__(self, channels, reduction=16, dilation=4):
        super(BAM, self).__init__()

        # 通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_att = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels // reduction, kernel_size=3, padding=dilation, dilation=dilation,
                      bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_att = self.channel_att(x)
        spatial_att = self.spatial_att(x)
        att = 1 + channel_att * spatial_att  # 加1防止过分抑制
        return x * att


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Apply convolution and activation without batch normalization."""
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv module with Conv fusing."""

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def forward_fuse(self, x):
        """Apply fused convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def fuse_convs(self):
        """Fuse parallel convolutions."""
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse


class RI(nn.Module):
    def __init__(self, c1, c2, *args, **kwargs):
        super(RI, self).__init__()

        # 1x3卷积核，用于捕捉纵向裂缝特征
        self.conv_1x3 = nn.Conv2d(c1, c2, kernel_size=(1, 3), stride=1, padding=(0, 1))

        # 3x1卷积核，用于捕捉横向裂缝特征
        self.conv_3x1 = nn.Conv2d(c1, c2, kernel_size=(3, 1), stride=1, padding=(1, 0))

        # 1x1卷积核，用于信息融合和特征压缩
        self.conv_1x1 = nn.Conv2d(c1, c2, kernel_size=1, stride=1)

        # 3x3卷积核，用于捕捉裂缝的通用特征
        self.conv_3x3 = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)


        # 最后一个卷积层，用于将不同卷积流的特征融合
        self.fusion_conv = nn.Conv2d(c2 * 4, c2, kernel_size=1, stride=1)

    def forward(self, x):
        # 分别经过1x3，3x1，1x1和3x3卷积核
        out_1x3 = self.conv_1x3(x)
        out_3x1 = self.conv_3x1(x)
        out_1x1 = self.conv_1x1(x)
        out_3x3 = self.conv_3x3(x)


        # 拼接四个不同卷积流的输出
        out = torch.cat((out_1x3, out_3x1, out_1x1, out_3x3), dim=1)
        # 融合特征
        out = self.fusion_conv(out)
        return out


class RI_C2f_BAM(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        bam = BAM(channels=self.c, reduction=16)



    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y2= y[0].clone()
        y2= bam(y2)
        y.append(y2)
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

if __name__ == '__main__':
    # 创建模块实例
    RI = RI_C2f_BAM(c1=256, c2=256)
    # 创建输入张量
    batch_size = 8
    input_tensor = torch.randn(batch_size, 256, 64, 64)
    # 运行模型并打印输入和输出的形状
    output_tensor =  RI(input_tensor)
    print("Input shape:", input_tensor.shape)  # 输入形状
    print("Output shape:", output_tensor.shape)  # 输出形状
