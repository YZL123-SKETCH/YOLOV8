import torch
import torch.nn as nn
import torch.nn.functional as F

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

# 测试代码
if __name__ == "__main__":
    x = torch.randn(1, 64, 32, 32)  # (batch, channels, height, width)
    ca = CoordinateAttention(in_channels=64)
    out = ca(x)
    print(x.shape)
    print(out.shape)  # 输出形状应与输入一致