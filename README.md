# CUB-200-2011 鸟类细粒度图像分类

使用经典卷积神经网络（MLP、LeNet、AlexNet、GoogLeNet、ResNet）在 CUB-200-2011 数据集上从零训练，实现 200 种鸟类的细粒度图像分类。

## 数据集

[CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) 是细粒度图像分类领域的经典基准数据集：

| 指标 | 数值 |
|------|------|
| 类别数 | 200 种鸟类 |
| 图片总数 | 11,788 |
| 划分方式 | 4:1 训练/验证（官方训练集内部），+ 官方测试集 |

## 模型

所有模型均从零训练，未使用预训练权重：

| 模型 | 输入尺寸 | 特点 |
|------|---------|------|
| MLP | 64×64 | 多层感知机，纯全连接 |
| LeNet | 32×32 | 经典 LeNet-5 结构 |
| AlexNet | 224×224 | 5 卷积 + 3 全连接 |
| GoogLeNet | 224×224 | Inception 多尺度 + 辅助分类器 |
| ResNet | 224×224 | 18 层残差网络 |

## 实验结果

| 模型 | Test Accuracy |
|------|-------------|
| GoogLeNet | 57.47% |
| ResNet | 47.64% |
| AlexNet | 10.49% |
| LeNet | 7.08% |
| MLP | 1.12% |
| **Ensemble** | **58.03%** |

> AlexNet 偏低原因：11×11 stride=4 大卷积核 + 无 BatchNorm，不适合鸟类细粒度特征提取。

## 创新点

| 创新 | 说明 |
|------|------|
| **CutMix 数据增强** | 随机裁剪拼接两张图片，提升模型泛化能力 |
| **SE 注意力机制** | Squeeze-and-Excitation 通道注意力模块（可插拔） |
| **Label Smoothing** | 软标签损失函数，防止模型过度自信 |
| **Cosine Warmup 调度器** | 学习率先线性预热再余弦退火衰减 |
| **混合精度训练 (AMP)** | 使用 FP16 加速训练，显存占用减半 |
| **模型集成预测** | 多模型软投票，综合提升准确率 |
| **断点续训** | 自动保存/加载 checkpoint，中断后可恢复 |

## 环境要求

```bash
# Anaconda 基础环境
conda create -n cub python=3.10
conda activate cub
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

仅依赖：Python 3.10+、PyTorch、torchvision、Pillow、NumPy（均为 Anaconda 基础环境标配）。

## 快速开始

```bash
python caoyuan2300130842.py
```

训练日志写入 `runs/`，使用 TensorBoard 查看：

```bash
tensorboard --logdir=runs
```

浏览器打开 `http://localhost:6006/` 查看训练曲线。

## 项目结构

```
CUB/
├── caoyuan2300130842.py    # 主代码文件
├── checkpoints/             # 模型断点文件
├── runs/                    # TensorBoard 训练日志
├── cub-200-2011/            # 数据集（需自行下载）
└── README.md
```

## 主要参数

可在 `caoyuan2300130842.py` 顶部全局配置中调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 64 | 批次大小 |
| `NUM_EPOCHS` | 80 | 训练轮数 |
| `LEARNING_RATE` | 0.001 | 学习率 |
| `WEIGHT_DECAY` | 1e-4 | 权重衰减 |
| `LABEL_SMOOTHING` | 0.1 | 标签平滑系数 |
| `CUTMIX_PROB` | 0.5 | CutMix 触发概率 |
| `USE_AMP` | True | 混合精度训练 |

## License

MIT
