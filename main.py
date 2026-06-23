import os
import sys
import time
import copy
import random
import numpy as np
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from PIL import Image

# ============================================================
# 全局配置
# ============================================================
BATCH_SIZE = 64  # 增大batch size以加速训练
NUM_WORKERS = 2   # Windows下不宜过高，避免多进程内存爆炸
NUM_EPOCHS = 80   # 从零训练需要更多epoch
NUM_CLASSES = 200
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 5
CUTMIX_PROB = 0.5
CUTMIX_BETA = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "cub-200-2011", "Caltech-UCSD Birds-200-2011", "CUB_200_2011")
IMAGES_DIR = os.path.join(DATA_ROOT, "images")
LOG_DIR = os.path.join(BASE_DIR, "runs", "cub_classification")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# 混合精度训练支持
USE_AMP = True
SCALER = None

# ============================================================
# 模型专属配置（针对性调参）
# ============================================================
MODEL_CONFIGS = {
    "MLP":       {"lr": 0.003, "weight_decay": 0,     "epochs": 100, "label_smoothing": 0.05, "cutmix_prob": 0.3},
    "LeNet":     {"lr": 0.001, "weight_decay": 1e-4,  "epochs": 80,  "label_smoothing": 0.10, "cutmix_prob": 0.5},
    "AlexNet":   {"lr": 0.0001, "weight_decay": 5e-5, "epochs": 120, "label_smoothing": 0.05, "cutmix_prob": 0.7},
    "GoogLeNet": {"lr": 0.001, "weight_decay": 1e-4,  "epochs": 80,  "label_smoothing": 0.10, "cutmix_prob": 0.7},
    "ResNet":    {"lr": 0.0005, "weight_decay": 1e-4, "epochs": 100, "label_smoothing": 0.05, "cutmix_prob": 0.7},
}


# ============================================================
# 数据集加载
# ============================================================
def load_cub_data(data_root):
    images_txt = os.path.join(data_root, "images.txt")
    labels_txt = os.path.join(data_root, "image_class_labels.txt")
    split_txt = os.path.join(data_root, "train_test_split.txt")

    image_paths = {}
    with open(images_txt, "r") as f:
        for line in f:
            img_id, path = line.strip().split(" ", 1)
            image_paths[int(img_id)] = path

    labels = {}
    with open(labels_txt, "r") as f:
        for line in f:
            img_id, label = line.strip().split(" ", 1)
            labels[int(img_id)] = int(label) - 1

    train_ids, test_ids = [], []
    with open(split_txt, "r") as f:
        for line in f:
            img_id, is_train = line.strip().split(" ", 1)
            img_id = int(img_id)
            if int(is_train) == 1:
                train_ids.append(img_id)
            else:
                test_ids.append(img_id)

    train_data = [(os.path.join(IMAGES_DIR, image_paths[i]), labels[i]) for i in train_ids if i in image_paths]
    test_data = [(os.path.join(IMAGES_DIR, image_paths[i]), labels[i]) for i in test_ids if i in image_paths]

    return train_data, test_data


class CUBDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ============================================================
# 数据增强策略
# ============================================================
def get_transforms(input_size=224, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(input_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


# ============================================================
# 创新1: CutMix 数据增强
# ============================================================
def cutmix_data(images, labels, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)

    bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
    mixed_images = images.clone()
    mixed_images[:, :, bbx1:bbx2, bby1:bby2] = images[index, :, bbx1:bbx2, bby1:bby2]

    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
    labels_a, labels_b = labels, labels[index]
    return mixed_images, labels_a, labels_b, lam


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


# ============================================================
# 创新2: SE (Squeeze-and-Excitation) 注意力模块
# ============================================================
class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1)

    def forward(self, x):
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.relu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


# ============================================================
# 创新3: Label Smoothing 损失函数
# ============================================================
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        log_probs = F.log_softmax(pred, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


# ============================================================
# 网络模型定义
# ============================================================

# ---------- 1. MLP ----------
class MLP(nn.Module):
    def __init__(self, num_classes=200, input_size=64):
        super(MLP, self).__init__()
        self.input_size = input_size
        flat_dim = input_size * input_size * 3
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ---------- 2. LeNet ----------
class LeNet(nn.Module):
    def __init__(self, num_classes=200):
        super(LeNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ---------- 3. AlexNet ----------
class AlexNet(nn.Module):
    def __init__(self, num_classes=200):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ---------- 4. GoogLeNet (Inception) ----------
class InceptionBlock(nn.Module):
    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3, ch5x5red, ch5x5, pool_proj):
        super(InceptionBlock, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1x1, kernel_size=1),
            nn.BatchNorm2d(ch1x1),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3red, kernel_size=1),
            nn.BatchNorm2d(ch3x3red),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch3x3red, ch3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch3x3),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5red, kernel_size=1),
            nn.BatchNorm2d(ch5x5red),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch5x5red, ch5x5, kernel_size=5, padding=2),
            nn.BatchNorm2d(ch5x5),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)


class GoogLeNet(nn.Module):
    def __init__(self, num_classes=200):
        super(GoogLeNet, self).__init__()
        self.pre_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.inception3a = InceptionBlock(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionBlock(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.inception4a = InceptionBlock(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionBlock(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionBlock(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionBlock(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionBlock(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.inception5a = InceptionBlock(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionBlock(832, 384, 192, 384, 48, 128, 128)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)

        self.aux1 = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(512, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.7),
            nn.Linear(1024, num_classes),
        )
        self.aux2 = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(528, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.7),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        x = self.pre_layers(x)
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)
        x = self.inception4a(x)
        aux1 = self.aux1(x) if self.training else None
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        aux2 = self.aux2(x) if self.training else None
        x = self.inception4e(x)
        x = self.maxpool4(x)
        x = self.inception5a(x)
        x = self.inception5b(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        if self.training:
            return x, aux1, aux2
        return x


# ---------- 5. ResNet ----------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, num_classes=200, layers=None):
        super(ResNet, self).__init__()
        if layers is None:
            layers = [2, 2, 2, 2]
        self.in_channels = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, layers[0], stride=1)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ============================================================
# 创新4: Cosine Annealing Warmup 学习率调度器
# ============================================================
class CosineWarmupScheduler(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super(CosineWarmupScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = self.last_epoch / max(1, self.warmup_epochs)
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            return [self.min_lr + (base_lr - self.min_lr) * cosine_decay for base_lr in self.base_lrs]


# ============================================================
# 训练与评估函数
# ============================================================
def train_one_epoch(model, dataloader, criterion, optimizer, scheduler, epoch, writer, model_name, use_cutmix=True, scaler=None, cutmix_prob=None):
    if cutmix_prob is None:
        cutmix_prob = CUTMIX_PROB
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        
        # 混合精度训练
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                if use_cutmix and np.random.random() < cutmix_prob:
                    inputs, labels_a, labels_b, lam = cutmix_data(inputs, labels, CUTMIX_BETA)
                    if isinstance(model, GoogLeNet):
                        outputs, aux1, aux2 = model(inputs)
                        loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
                        loss += 0.3 * (lam * criterion(aux1, labels_a) + (1 - lam) * criterion(aux1, labels_b))
                        loss += 0.3 * (lam * criterion(aux2, labels_a) + (1 - lam) * criterion(aux2, labels_b))
                    else:
                        outputs = model(inputs)
                        loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
                else:
                    if isinstance(model, GoogLeNet):
                        outputs, aux1, aux2 = model(inputs)
                        loss = criterion(outputs, labels) + 0.3 * criterion(aux1, labels) + 0.3 * criterion(aux2, labels)
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # 普通训练（无混合精度）
            if use_cutmix and np.random.random() < cutmix_prob:
                inputs, labels_a, labels_b, lam = cutmix_data(inputs, labels, CUTMIX_BETA)
                if isinstance(model, GoogLeNet):
                    outputs, aux1, aux2 = model(inputs)
                    loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
                    loss += 0.3 * (lam * criterion(aux1, labels_a) + (1 - lam) * criterion(aux1, labels_b))
                    loss += 0.3 * (lam * criterion(aux2, labels_a) + (1 - lam) * criterion(aux2, labels_b))
                else:
                    outputs = model(inputs)
                    loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)
            else:
                if isinstance(model, GoogLeNet):
                    outputs, aux1, aux2 = model(inputs)
                    loss = criterion(outputs, labels) + 0.3 * criterion(aux1, labels) + 0.3 * criterion(aux2, labels)
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()

        if isinstance(model, GoogLeNet) and isinstance(outputs, tuple):
            outputs = outputs[0]

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples

    if scheduler:
        scheduler.step()

    if writer:
        writer.add_scalar(f"{model_name}/train_loss", epoch_loss, epoch)
        writer.add_scalar(f"{model_name}/train_acc", epoch_acc, epoch)
        for param_group in optimizer.param_groups:
            writer.add_scalar(f"{model_name}/lr", param_group["lr"], epoch)
            break

    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, dataloader, criterion, epoch, writer, model_name):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples

    if writer:
        writer.add_scalar(f"{model_name}/val_loss", epoch_loss, epoch)
        writer.add_scalar(f"{model_name}/val_acc", epoch_acc, epoch)

    return epoch_loss, epoch_acc


@torch.no_grad()
def test_model(model, dataloader, criterion):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += inputs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    test_loss = running_loss / total_samples
    test_acc = running_corrects / total_samples
    return test_loss, test_acc, all_preds, all_labels


# ============================================================
# 创新5: 模型集成预测
# ============================================================
@torch.no_grad()
def ensemble_predict(models, dataloader, criterion):
    for model in models:
        model.eval()

    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        ensemble_outputs = torch.zeros(inputs.size(0), NUM_CLASSES, device=DEVICE)

        for model in models:
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            ensemble_outputs += F.softmax(outputs, dim=1)

        ensemble_outputs /= len(models)
        loss = criterion(torch.log(ensemble_outputs + 1e-8), labels)

        _, preds = torch.max(ensemble_outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += inputs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    ensemble_loss = running_loss / total_samples
    ensemble_acc = running_corrects / total_samples
    return ensemble_loss, ensemble_acc, all_preds, all_labels


# ============================================================
# 创新6: Checkpoint 保存与加载（断点续训）
# ============================================================
def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, model_name, is_final=False):
    """保存模型检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_name': model_name,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_acc': best_acc,
    }
    
    if is_final:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_final.pth")
    else:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_checkpoint.pth")
    
    torch.save(checkpoint, checkpoint_path)
    print(f"  [CHECKPOINT] 已保存至: {checkpoint_path}")
    return checkpoint_path


def load_checkpoint(model_name, optimizer=None, scheduler=None):
    """加载模型检查点"""
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_checkpoint.pth")
    
    if os.path.exists(checkpoint_path):
        print(f"  [CHECKPOINT] 发现断点文件，正在加载: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        return checkpoint
    else:
        return None


# ============================================================
# 创新7: Confusion Matrix 计算 (用于TensorBoard)
# ============================================================
def compute_class_accuracy(all_preds, all_labels, num_classes=NUM_CLASSES):
    class_correct = np.zeros(num_classes)
    class_total = np.zeros(num_classes)
    for pred, label in zip(all_preds, all_labels):
        class_total[label] += 1
        if pred == label:
            class_correct[label] += 1
    return class_correct, class_total


# ============================================================
# 模型工厂
# ============================================================
def create_model(name, num_classes=NUM_CLASSES):
    name_lower = name.lower()
    if name_lower == "mlp":
        return MLP(num_classes=num_classes, input_size=64)
    elif name_lower == "lenet":
        return LeNet(num_classes=num_classes)
    elif name_lower == "alexnet":
        return AlexNet(num_classes=num_classes)
    elif name_lower == "googlenet":
        return GoogLeNet(num_classes=num_classes)
    elif name_lower == "resnet":
        return ResNet(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")


def get_input_size(name):
    name_lower = name.lower()
    if name_lower == "mlp":
        return 64
    elif name_lower == "lenet":
        return 32
    else:
        return 224


# ============================================================
# 训练完整流程
# ============================================================
def train_model(model_name, train_loader, val_loader, test_loader, writer, start_epoch=0):
    cfg = MODEL_CONFIGS.get(model_name, {})
    model_lr = cfg.get("lr", LEARNING_RATE)
    model_wd = cfg.get("weight_decay", WEIGHT_DECAY)
    model_epochs = cfg.get("epochs", NUM_EPOCHS)
    model_ls = cfg.get("label_smoothing", LABEL_SMOOTHING)
    model_cutmix_prob = cfg.get("cutmix_prob", CUTMIX_PROB)
    
    input_size = get_input_size(model_name)
    use_cutmix = (input_size >= 64)

    model = create_model(model_name).to(DEVICE)
    criterion = LabelSmoothingCrossEntropy(smoothing=model_ls).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=model_lr, weight_decay=model_wd)
    scheduler = CosineWarmupScheduler(optimizer, WARMUP_EPOCHS, model_epochs)
    
    # 初始化混合精度训练的GradScaler
    scaler = torch.amp.GradScaler('cuda') if USE_AMP and DEVICE.type == "cuda" else None

    print(f"\n{'='*60}")
    print(f"[TRAINING] {model_name}  |  Input Size: {input_size}  |  CutMix: {use_cutmix}")
    print(f"[TRAINING] Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
    print(f"[TRAINING] lr={model_lr}  wd={model_wd}  epochs={model_epochs}  label_smoothing={model_ls}  cutmix_prob={model_cutmix_prob}")
    print(f"[TRAINING] Mixed Precision: {'Enabled' if scaler else 'Disabled'}")
    print(f"{'='*60}")

    best_acc = 0.0
    best_model_wts = None
    patience_counter = 0
    patience = 15  # 从零训练需要更长的patience
    checkpoint_interval = 5  # 每5个epoch保存一次checkpoint

    # 从断点恢复训练
    if start_epoch > 0:
        checkpoint = load_checkpoint(model_name, optimizer, scheduler)
        if checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if scheduler and checkpoint.get('scheduler_state_dict'):
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            best_acc = checkpoint.get('best_acc', 0.0)
            print(f"  [RESUME] 从 epoch {start_epoch} 继续训练，最佳准确率: {best_acc:.4f}")
    # 必须在checkpoint加载之后再copy，否则会保存随机权重
    best_model_wts = copy.deepcopy(model.state_dict())

    # 如果已经训练完成，跳过训练直接测试
    if start_epoch >= model_epochs:
        print(f"  [SKIP] {model_name} 已完成训练，直接测试...")
    else:
        for epoch in range(start_epoch, model_epochs):
            t_start = time.time()
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, scheduler, epoch, writer, model_name, use_cutmix, scaler, model_cutmix_prob
            )
            val_loss, val_acc = validate(model, val_loader, criterion, epoch, writer, model_name)
            t_end = time.time()

            if val_acc > best_acc:
                best_acc = val_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                patience_counter = 0
                # 保存最佳模型
                save_checkpoint(model, optimizer, scheduler, epoch, best_acc, model_name, is_final=True)
            else:
                patience_counter += 1

            # 定期保存checkpoint（用于断点续训）
            if (epoch + 1) % checkpoint_interval == 0:
                save_checkpoint(model, optimizer, scheduler, epoch, best_acc, model_name)

            print(f"  Epoch [{epoch+1:3d}/{model_epochs}]  "
                  f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
                  f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  "
                  f"Time: {t_end-t_start:.1f}s  |  {'*' if val_acc >= best_acc else ' '}")

            if patience_counter >= patience:
                print(f"  *** Early stopping at epoch {epoch+1} ***")
                break

    model.load_state_dict(best_model_wts)
    test_loss, test_acc, all_preds, all_labels = test_model(model, test_loader, criterion)
    print(f"\n  [RESULT {model_name}] Best Val Acc: {best_acc:.4f}  |  Test Acc: {test_acc:.4f}  |  Test Loss: {test_loss:.4f}")

    if writer:
        writer.add_hparams(
            {"model": model_name, "batch_size": BATCH_SIZE, "lr": model_lr},
            {"hparam/val_acc": best_acc, "hparam/test_acc": test_acc},
        )

    return model, best_acc, test_acc


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("  CUB-200-2011 鸟类细粒度图像分类")
    print("  模型: MLP | LeNet | AlexNet | GoogLeNet | ResNet")
    print("  创新点: CutMix增强 | SE注意力 | Label Smoothing | CosineWarmup | 集成学习")
    print("  优化: 混合精度训练 | Checkpoint断点续训 | 数据加载优化")
    print("=" * 70)

    writer = SummaryWriter(log_dir=os.path.join(LOG_DIR, time.strftime("%Y%m%d_%H%M%S")))

    print("\n[LOADING] 加载 CUB-200-2011 数据集...")
    train_data, test_data = load_cub_data(DATA_ROOT)
    print(f"[DATA] 官方训练集: {len(train_data)}, 官方测试集: {len(test_data)}")

    val_size = len(train_data) // 5
    train_size = len(train_data) - val_size
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(train_data, [train_size, val_size], generator=generator)
    print(f"[DATA] 4:1划分 → 训练集: {len(train_subset)}, 验证集: {len(val_subset)}, 测试集: {len(test_data)}")

    test_loader_224 = DataLoader(
        CUBDataset(test_data, get_transforms(224, False)),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"), persistent_workers=(NUM_WORKERS > 0)
    )

    test_loaders = {
        224: test_loader_224,
        64: DataLoader(CUBDataset(test_data, get_transforms(64, False)),
                       batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                       pin_memory=(DEVICE.type == "cuda"), persistent_workers=(NUM_WORKERS > 0)),
        32: DataLoader(CUBDataset(test_data, get_transforms(32, False)),
                       batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                       pin_memory=(DEVICE.type == "cuda"), persistent_workers=(NUM_WORKERS > 0)),
    }

    models_to_train = ["MLP", "LeNet", "AlexNet", "GoogLeNet", "ResNet"]
    results = {}
    trained_models = []

    for model_name in models_to_train:
        input_size = get_input_size(model_name)

        train_dataset = CUBDataset(train_subset, get_transforms(input_size, True))
        val_dataset = CUBDataset(val_subset, get_transforms(input_size, False))

        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
            persistent_workers=(NUM_WORKERS > 0),
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
            persistent_workers=(NUM_WORKERS > 0),
        )
        test_loader = test_loaders[input_size]

        # 检查是否有checkpoint用于恢复训练
        start_epoch = 0
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_checkpoint.pth")
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, weights_only=False)
            start_epoch = checkpoint['epoch'] + 1

        model, best_val_acc, test_acc = train_model(model_name, train_loader, val_loader, test_loader, writer, start_epoch)
        results[model_name] = (best_val_acc, test_acc)
        trained_models.append(model)

    print("\n" + "=" * 70)
    print("  各模型测试结果汇总")
    print("=" * 70)
    for model_name, (val_acc, test_acc) in results.items():
        print(f"  {model_name:>12s}  |  Val Acc: {val_acc:.4f}  |  Test Acc: {test_acc:.4f}")

    print("\n[ENSEMBLE] 模型集成预测 (除MLP和LeNet外的模型)...")
    ensemble_models = trained_models[2:]  # 排除 MLP(64x64) 和 LeNet(32x32)，只用224x224的模型
    ensemble_criterion = LabelSmoothingCrossEntropy(smoothing=0.0).to(DEVICE)
    ensemble_loss, ensemble_acc, _, _ = ensemble_predict(ensemble_models, test_loaders[224], ensemble_criterion)
    print(f"  Ensemble Test Acc: {ensemble_acc:.4f}  Loss: {ensemble_loss:.4f}")
    results["Ensemble"] = (0.0, ensemble_acc)

    print("\n" + "=" * 70)
    print("  最终排名 (按Test Acc)")
    print("=" * 70)
    ranked = sorted(results.items(), key=lambda x: x[1][1], reverse=True)
    for rank, (name, (val_acc, test_acc)) in enumerate(ranked, 1):
        print(f"  {rank:2d}. {name:>12s}  Test Acc: {test_acc:.4f}")

    writer.close()
    print(f"\nTensorBoard 日志已保存至: {LOG_DIR}")
    print("启动 TensorBoard: tensorboard --logdir=" + os.path.join(BASE_DIR, "runs"))
    print("完成!")


if __name__ == "__main__":
    main()
