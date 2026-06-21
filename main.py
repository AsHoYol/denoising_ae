# coding:utf-8
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False
import numpy as np

from params import Params
from model import AutoEncoder
from dataset import get_data_loaders, add_noise


def train(model, train_loader, criterion, optimizer, device, params, epoch):
    model.train()
    total_loss = 0.0
    batch_count = 0
    
    for batch_idx, (images, _) in enumerate(train_loader):
        # 将图像移动到设备
        images = images.to(device)
        
        # 添加噪声
        noisy_images = add_noise(images, params.noise_factor)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(noisy_images)
        loss = criterion(outputs, images)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        batch_count += 1
        
        # 打印训练信息
        if (batch_idx + 1) % params.print_step == 0:
            print(f"  [{batch_idx + 1}/{len(train_loader)}] Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / batch_count
    print(f"训练轮次 {epoch} 完成，平均损失: {avg_loss:.4f}")
    return avg_loss


def test(model, test_loader, criterion, device, params):
    model.eval()
    total_loss = 0.0
    batch_count = 0
    
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)
            noisy_images = add_noise(images, params.noise_factor)
            
            outputs = model(noisy_images)
            loss = criterion(outputs, images)
            
            total_loss += loss.item()
            batch_count += 1
    
    avg_loss = total_loss / batch_count
    print(f"测试平均损失: {avg_loss:.4f}")
    return avg_loss


def save_comparison(model, test_loader, device, params, epoch, num_images=5):
    model.eval()
    with torch.no_grad():
        # 获取一批测试图像
        images, _ = next(iter(test_loader))
        images = images[:num_images].to(device)
        noisy_images = add_noise(images, params.noise_factor)
        
        # 去噪
        denoised_images = model(noisy_images)
        
        # 转换为numpy数组用于绘图
        images = images.cpu().numpy()
        noisy_images = noisy_images.cpu().numpy()
        denoised_images = denoised_images.cpu().numpy()
        
        # 绘制对比图
        fig, axes = plt.subplots(3, num_images, figsize=(12, 6))
        
        for i in range(num_images):
            # 原始图像
            axes[0, i].imshow(images[i][0], cmap='gray')
            axes[0, i].axis('off')
            if i == 0:
                axes[0, i].set_title('原始图像', fontsize=10)
            
            # 噪声图像
            axes[1, i].imshow(noisy_images[i][0], cmap='gray')
            axes[1, i].axis('off')
            if i == 0:
                axes[1, i].set_title('噪声图像', fontsize=10)
            
            # 去噪图像
            axes[2, i].imshow(denoised_images[i][0], cmap='gray')
            axes[2, i].axis('off')
            if i == 0:
                axes[2, i].set_title('去噪图像', fontsize=10)
        
        plt.tight_layout()
        save_path = os.path.join(params.output_dir, f'comparison_epoch_{epoch}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"对比图已保存: {save_path}")


def main():
    # 加载参数
    params = Params()
    
    # 设置设备
    if params.use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print("使用GPU训练")
    else:
        device = torch.device("cpu")
        print("使用CPU训练")
    
    # 创建输出目录
    if not os.path.exists(params.output_dir):
        os.makedirs(params.output_dir)
    
    # 加载数据
    print("\n========== 加载数据 ==========")
    train_loader, test_loader = get_data_loaders(params)
    
    # 创建模型
    print("\n========== 创建模型 ==========")
    model = AutoEncoder(latent_dim=params.latent_dim).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters())}")
    
    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=params.lr)
    
    # 训练
    print("\n========== 开始训练 ==========")
    train_losses = []
    test_losses = []
    
    for epoch in range(1, params.epoch + 1):
        print(f"\n--- 第 {epoch}/{params.epoch} 轮训练 ---")
        
        # 训练
        train_loss = train(model, train_loader, criterion, optimizer, device, params, epoch)
        train_losses.append(train_loss)
        
        # 测试
        test_loss = test(model, test_loader, criterion, device, params)
        test_losses.append(test_loss)
        
        # 保存对比图
        save_comparison(model, test_loader, device, params, epoch)
        
        # 保存模型
        if epoch % 5 == 0:
            model_path = os.path.join(params.output_dir, f'model_epoch_{epoch}.pth')
            torch.save(model.state_dict(), model_path)
            print(f"模型已保存: {model_path}")
    
    # 绘制损失曲线
    print("\n========== 绘制损失曲线 ==========")
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, params.epoch + 1), train_losses, label='训练损失')
    plt.plot(range(1, params.epoch + 1), test_losses, label='测试损失')
    plt.xlabel('训练轮次')
    plt.ylabel('损失值')
    plt.title('训练和测试损失曲线')
    plt.legend()
    plt.grid(True)
    loss_curve_path = os.path.join(params.output_dir, 'loss_curve.png')
    plt.savefig(loss_curve_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"损失曲线已保存: {loss_curve_path}")
    
    print("\n========== 训练完成 ==========")
    print(f"最终测试损失: {test_losses[-1]:.4f}")


if __name__ == "__main__":
    main()
