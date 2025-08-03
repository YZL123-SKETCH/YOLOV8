import torch
import torch.nn as nn

class CoordinateAttention(nn.Module):
    def __init__(self, in_channels, reduction=32):
        super(CoordinateAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.mid_channels = max(8, in_channels // reduction)  # 防止通道数过小

        # X 方向 & Y 方向的全局池化
        self.conv1 = nn.Conv2d(in_channels, self.mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.mid_channels)
        self.act = nn.ReLU()

        # 生成 X 方向和 Y 方向的注意力
        self.conv_x = nn.Conv2d(self.mid_channels, in_channels, kernel_size=1, bias=False)
        self.conv_y = nn.Conv2d(self.mid_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch, channels, height, width = x.size()

        # Y 方向的全局池化 (H 方向池化，得到 [B, C, 1, W])
        y_pool = F.adaptive_avg_pool2d(x, (1, width))
        print(y_pool.shape)
        # X 方向的全局池化 (W 方向池化，得到 [B, C, H, 1])
        x_pool = F.adaptive_avg_pool2d(x, (height, 1))
        print(x_pool.shape)

        # 共享 MLP
        y_out = self.conv1(y_pool)
        print(y_out.shape)
        x_out = self.conv1(x_pool)
        print(x_out.shape)
        y_out = self.bn1(y_out)
        print(y_out.shape)
        x_out = self.bn1(x_out)
        print(x_out.shape)
        y_out = self.act(y_out)
        print(y_out.shape)
        x_out = self.act(x_out)
        print(x_out.shape)

        # 生成注意力权重
        y_out = self.conv_y(y_out)
        print(y_out.shape)
        x_out = self.conv_x(x_out)
        print(x_out.shape)

        # 使用 Sigmoid 归一化
        y_out = self.sigmoid(y_out)
        print(y_out.shape)
        x_out = self.sigmoid(x_out)
        print(x_out.shape)

        # 广播乘法
        out = x * y_out * x_out
        return out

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



class RI_C2f_CA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        ca = CoordinateAttention(self.c)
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
        y2= ca(y2)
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
    RI = RI_C2f_CA(c1=256, c2=256)
    # 创建输入张量
    batch_size = 8
    input_tensor = torch.randn(batch_size, 256, 64, 64)
    # 运行模型并打印输入和输出的形状
    output_tensor =  RI(input_tensor)
    print("Input shape:", input_tensor.shape)  # 输入形状
    print("Output shape:", output_tensor.shape)  # 输出形状
