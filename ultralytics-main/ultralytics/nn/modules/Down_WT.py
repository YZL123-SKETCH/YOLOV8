import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward

class Down_wt(nn.Module):
    def __init__(self, in_ch, out_ch):
        """
        初始化小波变换下采样模块
        :param in_ch: 输入通道数
        :param out_ch: 输出通道数
        """
        super(Down_wt, self).__init__()
        # 小波变换层 (Haar 小波)
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        # 1x1 卷积 + BN + ReLU
        self.conv_bn_relu = nn.Sequential(
            nn.Conv2d(in_ch * 4, out_ch, kernel_size=1, stride=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为 [batch_size, in_ch, height, width]
        :return: 输出张量，形状为 [batch_size, out_ch, height/2, width/2]
        """
        # 小波变换
        yL, yH = self.wt(x)  # yL: 低频分量, yH: 高频分量
        # 提取高频分量的三个方向
        y_HL = yH[0][:, :, 0, :, :]  # 水平方向
        y_LH = yH[0][:, :, 1, :, :]  # 垂直方向
        y_HH = yH[0][:, :, 2, :, :]  # 对角方向
        # 拼接低频和高频分量
        x = torch.cat([yL, y_HL, y_LH, y_HH], dim=1)
        # 1x1 卷积降维
        x = self.conv_bn_relu(x)
        return x


if __name__ == '__main__':
    # 创建模块实例
    Down_WT = Down_wt(in_ch=256, out_ch=256)
    # 创建输入张量
    batch_size = 8
    input_tensor = torch.randn(batch_size, 256, 64, 64)
    # 运行模型并打印输入和输出的形状
    output_tensor = Down_WT(input_tensor)
    print("Input shape:", input_tensor.shape)  # 输入形状
    print("Output shape:", output_tensor.shape)  # 输出形状