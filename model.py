# coding:utf-8
import torch
from torch import nn


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=32):
        super(AutoEncoder, self).__init__()
        
        # 编码器：逐步降低特征图尺寸，增加通道数
        self.encoder = nn.Sequential(
            # 输入: 1x28x28
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 输出: 16x14x14
            nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 输出: 32x7x7
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=7),                       # 输出: 64x1x1
            nn.ReLU(True),
            nn.Flatten(),                                           # 展平: 64
            nn.Linear(64, latent_dim)                               # 输出: latent_dim
        )
        
        # 解码器：从潜在空间重建图像
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),                              # 输出: 64
            nn.ReLU(True),
            nn.Unflatten(1, (64, 1, 1)),                           # 重塑: 64x1x1
            nn.ConvTranspose2d(64, 32, kernel_size=7),             # 输出: 32x7x7
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  # 输出: 16x14x14
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # 输出: 1x28x28
            nn.Sigmoid()  # 输出范围0-1
        )
    
    def forward(self, x):
        # 编码
        latent = self.encoder(x)
        # 解码
        output = self.decoder(latent)
        return output
    
    def encode(self, x):
        """仅执行编码过程"""
        return self.encoder(x)
    
    def decode(self, latent):
        """仅执行解码过程"""
        return self.decoder(latent)
