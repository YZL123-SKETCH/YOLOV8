import torch
import torch.nn as nn
from pytorch_wavelets import DWTInverse


class Up_wt(nn.Module):
    def __init__(self, in_ch, out_ch):
        """
        小波逆变换（IWT）上采样模块，适配 YOLOv8
        :param in_ch: 输入通道数（必须是 4 的倍数）
        :param out_ch: 输出通道数（最终通道数）
        """
        super(Up_wt, self).__init__()
        self.iwt = DWTInverse(mode='zero', wave='haar')  # 逆小波变换层 (Haar 小波)

        # 预处理：扩展通道数 2 倍，以匹配 IWT 的通道减少
        self.expand_channels = nn.Conv2d(in_ch, in_ch * 2, kernel_size=1, stride=1, bias=False)

        # 1x1 卷积调整通道数，匹配 YOLOv8
        self.conv_bn_relu = nn.Sequential(
            nn.Conv2d(in_ch // 2, out_ch, kernel_size=1, stride=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为 [batch_size, in_ch, height, width]
        :return: 输出张量，形状为 [batch_size, out_ch, height*2, width*2]
        """
        batch_size, in_ch, H, W = x.shape

        # **Step 1: 先扩展通道数**
        x = self.expand_channels(x)  # (B, in_ch*2, H, W)
        in_ch = in_ch * 2  # 更新通道数

        # **Step 2: 拆分成小波逆变换所需的4个分量**
        yL = x[:, :in_ch // 4, :, :]  # 低频分量
        y_HL = x[:, in_ch // 4:in_ch // 2, :, :]  # 高频（水平方向）
        y_LH = x[:, in_ch // 2:3 * in_ch // 4, :, :]  # 高频（垂直方向）
        y_HH = x[:, 3 * in_ch // 4:, :, :]  # 高频（对角方向）

        # 组合成逆小波变换输入
        yH = [torch.stack([y_HL, y_LH, y_HH], dim=2)]
        x = self.iwt((yL, yH))  # 逆小波变换，恢复分辨率

        # **Step 3: 用 1x1 卷积降维**
        x = self.conv_bn_relu(x)

        return x


if __name__ == '__main__':
    # 创建上采样模块实例
    Up_WT = Up_wt(in_ch=256, out_ch=256)  # 保持通道数一致

    # 创建输入张量
    batch_size = 8
    input_tensor = torch.randn(batch_size, 256, 32, 32)  # (batch_size, in_ch, H, W)

    # 运行模型并打印输入和输出的形状
    output_tensor = Up_WT(input_tensor)
    print("Input shape:", input_tensor.shape)  # (8, 256, 32, 32)
    print("Output shape:", output_tensor.shape)  # (8, 256, 64, 64)

