import torch
import torch.nn as nn


class RIModule(nn.Module):
    def __init__(self, in_channels, out_channels, *args, **kwargs):
        super(RIModule, self).__init__()

        # 1x3卷积核，用于捕捉纵向裂缝特征
        self.conv_1x3 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), stride=1, padding=(0, 1))

        # 3x1卷积核，用于捕捉横向裂缝特征
        self.conv_3x1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), stride=1, padding=(1, 0))

        # 1x1卷积核，用于信息融合和特征压缩
        self.conv_1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1)

        # 3x3卷积核，用于捕捉裂缝的通用特征
        self.conv_3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)





        # 最后一个卷积层，用于将不同卷积流的特征融合
        self.fusion_conv = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1, stride=1)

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


if __name__ == '__main__':
    input_image = torch.randn(1, 128, 64, 64)
    model = RIModule(in_channels=128, out_channels=128)
    output = model(input_image)
    print(input_image.shape)
    print(output.shape)  # 输出特征图的形状
# 示例输入：假设输入图像大小为(3, 256, 256)，即3个通道，256x256的图像