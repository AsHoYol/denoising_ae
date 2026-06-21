# coding:utf-8

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


def get_data_loaders(params):
    # 数据预处理：转换为张量
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # 下载并加载训练集
    train_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    # 下载并加载测试集
    test_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=params.batch_size,
        shuffle=True,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=params.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    return train_loader, test_loader


def add_noise(images, noise_factor=0.5):
    # 给图像添加高斯噪声
    
    noise = torch.randn_like(images) * noise_factor
    noisy_images = images + noise
    # 将值限制在[0, 1]范围内
    noisy_images = torch.clamp(noisy_images, 0., 1.)
    return noisy_images
