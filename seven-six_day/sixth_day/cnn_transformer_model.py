# 实现中心差分卷积
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn.functional as F
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Conv2d_cd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):

        super(Conv2d_cd, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        out_normal = self.conv(x)

        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            # pdb.set_trace()
            [C_out, C_in, kernel_size, kernel_size] = self.conv.weight.shape
            kernel_diff = self.conv.weight.sum(2).sum(2)
            kernel_diff = kernel_diff[:, :, None, None]
            out_diff = F.conv2d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride, padding=0,
                                groups=self.conv.groups)

            return out_normal - self.theta * out_diff

class CNNTransformerSignalModel(nn.Module):
    def __init__(self, input_channels, num_classes, cnn_filters=32, transformer_dim=128, num_heads=4,
                 num_transformer_layers=2):
        super(CNNTransformerSignalModel, self).__init__()

        # CNN 部分
        self.cnn1 = nn.Conv1d(in_channels=input_channels, out_channels=cnn_filters, kernel_size=3, stride=1, padding=1)
        self.cnn2 = nn.Conv1d(in_channels=cnn_filters, out_channels=cnn_filters * 2, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # 线性变换，将 CNN 输出调整为 Transformer 输入
        self.transformer_input_dim = cnn_filters * 2
        self.input_projection = nn.Linear(self.transformer_input_dim, transformer_dim)

        # Transformer 模块
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=transformer_dim * 4,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(self.transformer_layer, num_layers=num_transformer_layers)

        # 分类头
        self.fc1 = nn.Linear(transformer_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x): # 如果输入为[16,2048]
        # CNN 部分
        if x.dim() == 2:  # 检查输入是否为 2D 张量
            x = x.unsqueeze(1)  # [B, L] -> [B, 1, L]        #  输出形状：[16, 1, 2048]
        x = self.cnn1(x)  # [B, C, L] -> [B, F, L]           #  输出形状：[16, 32, 2048]
        x = F.relu(x)
        x = self.cnn2(x)  # [B, F, L] -> [B, F*2, L]         ＃　输出形状：[16, 64, 2048]
        x = F.relu(x)
        x = self.pool(x)  # [B, F*2, L] -> [B, F*2, L//2]    #   输出形状：[16, 64, 1024]

        # 调整为 Transformer 输入
        x = x.permute(2, 0, 1)
        # [B, F*2, L//2] -> [L//2, B, F*2]                   # [16, 64, 1024] -> [1024, 16, 64]
        x = self.input_projection(x)
        # [L//2, B, F*2] -> [L//2, B, transformer_dim]       #输出形状：[1024, 16, 128]

        # Transformer 部分
        transformer_output = self.transformer(x)  # [L//2, B, transformer_dim]  #输出形状：[1024, 16, 128]
        transformer_output = torch.mean(transformer_output, dim=0, keepdim=True)
        # [L//2, B, transformer_dim] -> [B, transformer_dim]

        # 全局平均池化
        global_avg_pooled_output = torch.mean(transformer_output, dim=0)
        # [L//2, B, transformer_dim] -> [B,transformer_dim]   # [1024, 16, 128] -> [16, 128]

        # 分类头
        x = F.relu(self.fc1(global_avg_pooled_output))       # [16, transformer_dim] -> [B, 128]
        x = self.fc2(x)                                      # [B, 128] -> [16, 10]

        return x


