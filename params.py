# coding:utf-8

class Params(object):
    # 训练相关参数
    lr = 0.001              # 学习率
    batch_size = 64         # 批大小
    epoch = 20              # 训练轮数
    noise_factor = 0.5      # 噪声强度
    
    # 模型相关参数
    latent_dim = 32         # 潜在空间维度
    
    # 数据相关参数
    img_size = 28           # 图像尺寸(MNIST为28x28)
    
    # 输出相关参数
    output_dir = "./output" # 输出目录
    print_step = 100        # 打印间隔
    
    # 设备设置
    use_gpu = False          # 是否使用GPU
