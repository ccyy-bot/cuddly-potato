# CUB-200-2011 鸟类细粒度图像分类 🐦

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

使用 **5 种经典神经网络**（MLP、LeNet、AlexNet、GoogLeNet、ResNet）在 **CUB-200-2011** 数据集上**从零训练**，实现 200 种鸟类的细粒度图像分类。集成 **CutMix 增强 + Label Smoothing + Cosine Warmup + AMP 混合精度 + 断点续训** 等多项技术创新。

> 🔬 最佳模型 GoogLeNet 达到 **57.47%** Top-1 测试准确率，5 模型集成进一步提升至 **58.03%**。

---

## 📋 目录

- [数据集](#-数据集)
- [快速开始](#-快速开始)
- [模型体系](#-模型体系)
- [超参数配置](#-超参数配置)
- [调参过程（9次运行演进）](#-调参过程9次运行演进)
- [实验结果](#-实验结果)
- [技术创新全景](#-技术创新全景)
- [查看本地可视化](#-查看本地可视化tensorboard)
- [项目结构](#-项目结构)
- [环境依赖](#-环境依赖)
- [License](#-license)

---

## 🗂️ 数据集

[CUB-200-2011](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html)（Caltech-UCSD Birds-200-2011）是细粒度图像分类领域的经典基准数据集：

| 指标 | 数值 |
|------|:----:|
| 🐦 **鸟类类别** | **200** 种 |
| 🖼️ **图片总数** | **11,788** 张 |
| 🏋️ **官方训练集** | 5,994 张 |
| 🧪 **官方测试集** | 5,794 张 |
| 📏 **图像尺寸** | 各图片原始尺寸不一 |
| 🏷️ **附加标注** | 边界框、15 个身体部件关键点、312 个二值属性 |

**划分方式**：官方训练集内部 **4:1 随机拆分为训练/验证集**（种子 42），官方测试集独立用于最终评测。

---

## 🚀 快速开始

### 1️⃣ 下载数据集

```bash
# 从官网下载 CUB-200-2011 数据集
wget https://data.caltech.edu/records/20098-6/files/CUB_200_2011.tgz
tar -xzf CUB_200_2011.tgz
# 放置到项目目录下的 cub-200-2011/Caltech-UCSD Birds-200-2011/CUB_200_2011/
```

### 2️⃣ 安装依赖

```bash
conda create -n cub python=3.10
conda activate cub
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow tensorboard
```

### 3️⃣ 运行训练

```bash
python main.py
```

程序会自动执行以下流程：
- 加载 CUB-200-2011 数据集
- **依次训练 5 个模型**（MLP → LeNet → AlexNet → GoogLeNet → ResNet）
- 每个模型：训练 → 验证 → 早停 → 保存最佳 checkpoint
- 输出每个模型的 **Val Acc** 和 **Test Acc**
- 打印 **最终排名**

### 4️⃣ 查看训练曲线

```bash
tensorboard --logdir=runs
# 浏览器打开 http://localhost:6006/
```

> 项目已自带 9 次运行的完整 TensorBoard 日志（共 ~54 个事件文件），**下载数据集后即可直接打开查看训练曲线**，无需重新训练。

---

## 🏗️ 模型体系

所有模型均**从零训练**，未使用任何预训练权重（ImageNet 等）：

### 1️⃣ MLP（多层感知机）— 基线模型

```
输入: 64×64×3 → Flatten(12288)
  ↓ Linear(12288→2048) + ReLU + Dropout(0.5)
  ↓ Linear(2048→1024) + ReLU + Dropout(0.5)
  ↓ Linear(1024→512)  + ReLU + Dropout(0.3)
  ↓ Linear(512→200)
```

> **参数量**: ~3070 万 | **特点**: 纯全连接，无空间特征提取能力

### 2️⃣ LeNet（改进版 LeNet-5）

```
输入: 32×32×3
  ↓ Conv2d(3→6, k=5) + ReLU + MaxPool(2)
  ↓ Conv2d(6→16, k=5) + ReLU + MaxPool(2)
  ↓ Flatten → Linear(400→120→84) + Dropout(0.5)
  ↓ Linear(84→200)
```

> **参数量**: ~12.7 万 | **特点**: 经典 LeNet-5 现代改进，加入 Dropout，3 通道 RGB 输入

### 3️⃣ AlexNet（改进版）

```
输入: 224×224×3
  ↓ Conv(3→64, k=11, s=4) + ReLU + MaxPool                 ← 大卷积核
  ↓ Conv(64→192, k=5) + ReLU + MaxPool
  ↓ Conv(192→384→256→256, k=3) × 3 + ReLU + MaxPool
  ↓ Flatten → Linear(9216→4096→4096→200) + Dropout(0.5)
```

> **参数量**: ~6100 万 | **特点**: **无 BatchNorm**，大卷积核(k=11)，对 lr 极其敏感

### 4️⃣ GoogLeNet（冠军模型 🏆）

```
输入: 224×224×3
  ↓ Conv7×7 + BN + MaxPool → Conv1×1 → Conv3×3 + BN + MaxPool
  ↓ Inception3a(192→256) → 3b(256→480) → MaxPool
  ↓ Inception4a(480→512) → [辅助分类器1]                         ← 多尺度+辅助梯度
  ↓ 4b(512) → 4c(512) → 4d(512→528) → [辅助分类器2]
  ↓ 4e(528→832) → MaxPool → 5a(832) → 5b(832→1024)
  ↓ GlobalAvgPool → Dropout(0.4) → Linear(1024→200)
```

**InceptionBlock 内部（4 分支并行）**：
```
输入通道
  ├─ 分支1: Conv 1×1           → 捕捉点状特征
  ├─ 分支2: Conv 1×1 + Conv 3×3 → 捕捉局部纹理
  ├─ 分支3: Conv 1×1 + Conv 5×5 → 捕捉更大模式
  └─ 分支4: MaxPool + Conv 1×1  → 保留背景信息
              ↓ 4 分支输出拼接
```

> **参数量**: ~1000 万 | **特点**: 9 个 Inception 多尺度模块 + 2 个辅助分类器提供梯度正则化，所有卷积后带 **BatchNorm**

### 5️⃣ ResNet（ResNet-18 风格）

```
输入: 224×224×3
  ↓ Conv7×7 + BN + ReLU → MaxPool
  ↓ Layer1: [BasicBlock(64)]×2         ← 残差学习，无下采样
  ↓ Layer2: [BasicBlock(64→128)]×2     ← stride=2 下采样
  ↓ Layer3: [BasicBlock(128→256)]×2
  ↓ Layer4: [BasicBlock(256→512)]×2
  ↓ GlobalAvgPool → Linear(512→200)
```

**BasicBlock 残差块**：
```
输入 → Conv3×3 + BN + ReLU → Conv3×3 + BN ──→ 相加 → ReLU → 输出
                                            ↑
                                  Shortcut (1×1 Conv, 维度变化时)
```

> **参数量**: ~1100 万 | **特点**: 残差连接解决深层退化 + 全 BN，无 Dropout

---

## ⚙️ 超参数配置

### 全局超参数

| 参数 | 默认值 | 说明 |
|------|:-----:|------|
| `BATCH_SIZE` | **64** | 批量大小 |
| `NUM_WORKERS` | 2 | 数据加载并行进程（Windows 限制） |
| `WARMUP_EPOCHS` | **5** | 学习率预热轮数 |
| `CUTMIX_BETA` | **1.0** | CutMix Beta 分布参数 |
| `USE_AMP` | **True** | 混合精度训练 (FP16) |
| `patience` | **15** | 早停耐心值 |

### 各模型专属超参数（针对性调参结果）

| 模型 | 学习率 | 权重衰减 | 训练轮数 | 标签平滑ε | CutMix概率 | 输入尺寸 |
|:----|:-----:|:--------:|:--------:|:---------:|:----------:|:--------:|
| **MLP** | 0.001 | 5e-5 | **120** | **0.05** | **0.3** | 64×64 |
| **LeNet** | **0.002** | 1e-4 | **120** | **0.10** | 0.5 | 32×32 |
| **AlexNet** | **0.0001** | 5e-5 | **120** | 0.05 | **0.7** | 224×224 |
| **GoogLeNet** | 0.001 | 1e-4 | **80** | **0.10** | **0.7** | 224×224 |
| **ResNet** | 0.0005 | 1e-4 | **100** | 0.05 | **0.7** | 224×224 |

**调参策略要点**：
- **MLP**：最低 CutMix(0.3)，全连接层对混合增强不敏感；标签平滑 0.05 防过度平滑
- **LeNet**：最高 lr(0.002)，模型简单需更快收敛；最高标签平滑(0.10)防过拟合
- **AlexNet**：**最低 lr(0.0001)**——无 BN 导致对学习率极端敏感，lr=0.001 时完全无法收敛
- **GoogLeNet**：标准 lr(0.001) + 最高 CutMix(0.7)，充分利用多尺度特征
- **ResNet**：次低 lr(0.0005) + 较高 CutMix(0.7)

---

## 🔬 调参过程（9次运行演进）

| 阶段 | 运行 | 关键观察 | 采取操作 |
|:---:|:----:|:---------|:---------|
| 1️⃣ | ①~③ | AlexNet 初始 lr=0.001，val_acc < 1% | **确认 AlexNet 对 lr 极端敏感** |
| 2️⃣ | ④~⑥ | **引入模型专属配置** | AlexNet lr → **0.0001**，开始收敛 |
| 3️⃣ | ⑦ | AlexNet 80 epoch，val_acc = 9.77% | 确认仍需更多迭代 |
| 4️⃣ | ⑧ | AlexNet 119 epoch，**val_acc = 25.79%** | GoogLeNet → 58.35%，ResNet → 48.25% |
| 5️⃣ | **⑨** | **最终完整运行** | GoogLeNet **57.60%**, ResNet **46.49%** |

**关键发现**：
1. **AlexNet 对学习率最敏感**：lr=0.001 时 val<1%，降至 0.0001 后才正常训练
2. **AlexNet 需要更多迭代**：16→80→120 epoch，准确率逐步提升
3. **GoogLeNet 稳定最优**：各运行 val_acc 稳定在 55~58%，对超参数不敏感
4. **ResNet 次优且稳定**：46~48%，残差结构优势显著

---

## 📊 实验结果

### 最终排名

| 排名 | 模型 | 最佳验证准确率 | **测试准确率** | 训练轮数 |
|:---:|:----:|:-------------:|:-------------:|:--------:|
| 🥇 | **GoogLeNet** 🏆 | 57.60% | **57.47%** | 80 |
| 🥈 | **ResNet** | 46.49% | **48.62%** | 100 |
| 🥉 | **AlexNet** | 26.13% | **25.23%** | 119 |
| 4 | **LeNet** | 8.93% | **8.01%** | 120 |
| 5 | **MLP** | 1.84% | **3.11%** | 120 |
| — | **Ensemble 🎯** | — | **58.03%** | 5模型软投票 |

### 各模型训练过程行为

| 模型 | 训练行为 |
|:----|:---------|
| **GoogLeNet** | Loss 从 8.53 → <2，train_acc **63.87%**，val_acc **57.60%**，泛化最佳 |
| **ResNet** | Loss 平稳下降，train_acc **66.56%**，test_acc 高于 val，验证集更严格 |
| **AlexNet** | 训练最困难，119 epoch 后 train 41.93% / val 26.13%，存在过拟合 |
| **LeNet** | 模型容量不足，val_acc 最高 6.43%，接近随机 (1/200=0.5%) |
| **MLP** | 无卷积能力，val_acc 最高 1.84%，基本等同于随机 |

### 结果分析

- **GoogLeNet 夺冠**：Inception 多尺度(1×1/3×3/5×5)同时捕捉鸟类不同部位（喙、翅膀、羽毛纹理）细粒度特征；辅助分类器提供额外梯度正则化
- **ResNet 紧随**：残差连接使 18 层稳定训练，但缺少多尺度特征提取导致精度略低
- **AlexNet 落后主因**：11×11 大卷积核适合 ImageNet 粗粒度分类，对鸟类细粒度特征过于粗糙；无 BN 导致训练不稳定
- **Ensemble 提升有限**：仅从 57.47%→58.03%(+0.56%)，弱模型(MLP/LeNet)贡献噪声
- **对比预训练模型**：从零训练的 GoogLeNet(57.47%)低于预训练 ResNet-50 的典型水平(80%+)，符合预期

---

## 💡 技术创新全景

| 创新点 | 状态 | 说明 |
|:-------|:----:|:-----|
| **CutMix 数据增强** | ✅ **已启用** | Beta=1.0，逐模型配置触发概率(0.3~0.7) |
| **CutMix + 辅助分类器联合损失** | ✅ **已启用** | GoogLeNet 独有，混合区域 lam 正确加权到两个辅助损失 |
| **自适应 CutMix 开关** | ✅ **已启用** | `use_cutmix = (input_size >= 64)`，LeNet(32×32)自动关闭 |
| **Label Smoothing 损失** | ✅ **已启用** | 逐模型配置 ε=0.05~0.10 |
| **Cosine Warmup 调度器** | ✅ **已启用** | 5 轮预热 + 余弦退火衰减至 min_lr=1e-6 |
| **AMP 混合精度训练** | ✅ **已启用** | `torch.amp.autocast` + `GradScaler`，FP16 加速训练 |
| **Checkpoint 断点续训** | ✅ **已启用** | 双保存：最佳模型(`_final.pth`) + 每 5 轮中间断点(`_checkpoint.pth`) |
| **Early Stopping 早停** | ✅ **已启用** | patience=15，验证集连续未提升时自动停止 |
| **多分辨率测试加载器** | ✅ **已启用** | 224/64/32 三个独立测试加载器，按模型输入尺寸匹配 |
| **GoogLeNet 训练/推理自动切换** | ✅ **已启用** | `self.training` 控制辅助分类器输出，无需手动管理 |
| SE 注意力模块 (Squeeze-and-Excitation) | ⏳ **已定义未启用** | 可插拔通道注意力，等待嵌入模型 |
| 类别级准确率统计 | ⏳ **已定义未调用** | `compute_class_accuracy()` 函数完备但主流程未接入 |
| 模型集成 (Ensemble) | ⏳ **已实现结果** | 需外部脚本执行 5 模型软投票 |

### 关键代码亮点

**CutMix + GoogLeNet 辅助损失联合计算**（`train_one_epoch`）：
```python
if isinstance(model, GoogLeNet):
    outputs, aux1, aux2 = model(inputs)
    loss = lam * criterion(outputs, labels_a) + (1-lam) * criterion(outputs, labels_b)
    loss += 0.3 * (lam * criterion(aux1, labels_a) + (1-lam) * criterion(aux1, labels_b))
    loss += 0.3 * (lam * criterion(aux2, labels_a) + (1-lam) * criterion(aux2, labels_b))
```

**Cosine Warmup 调度器**（`CosineWarmupScheduler`）：
```python
def get_lr(self):
    if self.last_epoch < self.warmup_epochs:
        alpha = self.last_epoch / max(1, self.warmup_epochs)
        return [base_lr * alpha for base_lr in self.base_lrs]         # 线性预热
    else:
        progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))           # 余弦退火
        return [self.min_lr + (base_lr - self.min_lr) * cosine_decay for base_lr in self.base_lrs]
```

**Label Smoothing 交叉熵**（`LabelSmoothingCrossEntropy`）：
```python
def forward(self, pred, target):
    log_probs = F.log_softmax(pred, dim=-1)
    nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)  # 标准NLL
    smooth_loss = -log_probs.mean(dim=-1)                                         # 均匀分布正则
    loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
    return loss.mean()
```

---

## 📈 查看本地可视化 (TensorBoard)

### 方法一：直接查看已有的 9 次训练日志

项目已包含 **9 次完整训练运行**的 TensorBoard 事件文件（`runs/cub_classification/`），**无需重新训练**即可查看：

```bash
# 在项目根目录下执行
tensorboard --logdir=runs
```

然后浏览器打开：**[http://localhost:6006/](http://localhost:6006/)**

### 方法二：查看当前日志

```bash
# 仅查看最新一次运行的日志
tensorboard --logdir=runs/cub_classification
```

### TensorBoard 界面详解

启动后在浏览器中可以看到以下标量曲线：

| 标量名称 | 内容 |
|:---------|:-----|
| `{model}/train_loss` | 训练损失曲线（应呈下降趋势） |
| `{model}/train_acc` | 训练准确率曲线（应呈上升趋势） |
| `{model}/val_loss` | 验证损失曲线（监测过拟合） |
| `{model}/val_acc` | 验证准确率曲线（模型选择依据） |
| `{model}/lr` | 学习率变化曲线（预热→余弦衰减） |

> 💡 **提示**：在 TensorBoard 左侧勾选多个模型可以**直接对比**不同模型的训练曲线

### 支持的浏览器可视化

- [Scalars 面板](http://localhost:6006/#scalars) — 查看所有训练和验证指标曲线
- [HParams 面板](http://localhost:6006/#hparams) — 查看各模型最终 val/test acc 对比
- [Graphs 面板](http://localhost:6006/#graphs) — 查看模型计算图结构

### 从零重新训练并查看

如果需要重新训练并生成新的日志：

```bash
# 1. 训练所有模型（约需数小时，取决于GPU）
python main.py

# 2. 启动 TensorBoard 查看新日志
tensorboard --logdir=runs
```

---

## 📁 项目结构

```
CUB/
├── main.py                        # 🔥 核心代码（892行）：数据加载、5个模型定义、训练/验证/测试
├── README.md                      # 本文件
├── .gitignore                     # Git忽略规则
│
├── cub-200-2011/                  # 📦 数据集（需自行下载）
│   └── Caltech-UCSD Birds-200-2011/
│       └── CUB_200_2011/
│           ├── images.txt         # 图片ID→路径映射（11,788条）
│           ├── image_class_labels.txt  # 图片ID→类别ID（1-200）
│           ├── train_test_split.txt    # 官方训练/测试划分
│           ├── bounding_boxes.txt      # 边界框标注
│           ├── classes.txt         # 200个鸟类名称
│           ├── attributes/         # 312个二值属性标注
│           ├── parts/              # 15个身体部件关键点
│           └── images/             # 🖼️ 200个子目录，各~60张JPG
│
├── checkpoints/                   # 💾 模型断点文件
│   ├── MLP_checkpoint.pth         # 中间断点（每5轮保存）
│   ├── MLP_final.pth              # 最佳模型
│   ├── LeNet_checkpoint.pth / LeNet_final.pth
│   ├── AlexNet_checkpoint.pth / AlexNet_final.pth
│   ├── GoogLeNet_checkpoint.pth / GoogLeNet_final.pth
│   └── ResNet_checkpoint.pth / ResNet_final.pth
│
└── runs/                          # 📊 TensorBoard 训练日志
    └── cub_classification/
        ├── 20260622_205030/       # 第1次运行
        ├── 20260622_214422/       # 第2次运行
        ├── ...
        └── 20260623_221203/       # 第9次运行（最新最优）
```

---

## 🔧 环境依赖

| 依赖 | 版本 | 说明 |
|:-----|:----:|:-----|
| Python | ≥ 3.10 | — |
| PyTorch | ≥ 2.0 | GPU 加速训练 |
| torchvision | ≥ 0.15 | 图像变换与数据加载 |
| NumPy | — | 数据处理 |
| Pillow | — | 图像 I/O |
| TensorBoard | — | 训练可视化（可选） |

```bash
# 完整安装命令
conda create -n cub python=3.10
conda activate cub
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow tensorboard
```

> 💡 如使用 CPU 训练，将 pip 命令中的 `cu128` 改为 `cpu`；训练速度较慢属正常现象。

---

## 📄 License

[MIT License](LICENSE)

---

## 🌟 致谢

- [CUB-200-2011 数据集](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html) — Caltech
- [PyTorch](https://pytorch.org/) — 深度学习框架
- [TensorBoard](https://www.tensorflow.org/tensorboard) — 训练可视化
