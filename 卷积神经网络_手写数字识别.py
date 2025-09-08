'''
作者：宇宙第一帅
时间：2024/7/26
'''
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 设置随机种子保证可重复性
torch.manual_seed(42)
np.random.seed(42)

# 自动选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

# 创建数据目录
data_dir = './data'
os.makedirs(data_dir, exist_ok=True)


# %% 数据预处理模块
def load_datasets(ratio=0.01):
    """加载并采样MNIST数据集"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 完整数据集
    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, transform=transform)

    # 随机采样
    def _subset(dataset, ratio):
        indices = np.random.choice(len(dataset), size=int(len(dataset) * ratio), replace=False)
        return Subset(dataset, indices)

    return _subset(train_set, ratio), _subset(test_set, ratio)


# 加载数据
train_set, test_set = load_datasets(ratio=1)
train_set, val_set = random_split(train_set, [int(0.8 * len(train_set)), len(train_set) - int(0.8 * len(train_set))])
#print(type(test_set))
# 创建数据加载器
BATCH_SIZE = 32
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)
for data,label in test_loader:
    print(label)
    #print(data.shape)  #28x28
print(f"训练样本: {len(train_set)}, 验证样本: {len(val_set)}, 测试样本: {len(test_set)}")


# %% 模型定义模块，参数可变卷积神经网络
class FlexibleCNN(nn.Module):
    """可配置深度和卷积核的CNN"""

    def __init__(self, depth=2, kernel_size=3):
        super(FlexibleCNN, self).__init__()
        layers = []
        in_channels = 1
        # 输出特征图的通道数即卷积层中卷积核的数量
        base_channels = 32

        # 构建卷积层
        for d in range(depth):
            layers += [
                #padding=kernel_size // 2
                nn.Conv2d(in_channels, base_channels, kernel_size,padding=kernel_size // 2),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ]
            in_channels = base_channels
            base_channels *= 2

        self.features = nn.Sequential(*layers)
        layers2 = [
            nn.Linear(self._get_final_size(),30),
            nn.ReLU(),
            nn.Linear(30,10)
        ]
        self.classifier = nn.Sequential(*layers2)

    def _get_final_size(self):
        """计算最终特征图尺寸"""
        with torch.no_grad():
            #批量大小为1，通道为1，28x28
            dummy = torch.zeros(1, 1, 28, 28)
            #view(*shape)输入为可变长整数，size(1)计算大小
            return self.features(dummy).view(1, -1).size(1)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# %% 训练验证模块
def train_model(model, train_loader, val_loader, epochs=10):
    """模型训练与验证"""
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    train_losses = []
    val_accs = []

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            #.item方法将loss由tensor转化为python标量值
            running_loss += loss.item() * inputs.size(0)

        # 验证阶段
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                #取维度为1的最大值，返回最大值和其下标
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # 记录指标
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct / total
        train_losses.append(epoch_loss)
        val_accs.append(epoch_acc)

        print(f"Epoch {epoch + 1}/{epochs} | Loss: {epoch_loss:.4f} | Val Acc: {epoch_acc:.4f}")

    return train_losses, val_accs


# %% 对比实验模块
def run_comparison_experiments():
    """执行不同深度和卷积核的对比实验"""
    # 网络深度对比
    depth_results = {}
    for depth in [2, 3, 4]:
        print(f"\n正在训练深度为 {depth} 的模型...")
        model = FlexibleCNN(depth=depth)
        train_loss, val_acc = train_model(model, train_loader, val_loader, epochs=15)
        depth_results[depth] = (train_loss, val_acc)

    # 卷积核大小对比
    kernel_results = {}
    for kernel_size in [2 ,5 ,7 ]:
        print(f"\n正在训练卷积核为 {kernel_size}x{kernel_size} 的模型...")
        model = FlexibleCNN(kernel_size=kernel_size)
        train_loss, val_acc = train_model(model, train_loader, val_loader, epochs=15)
        kernel_results[kernel_size] = (train_loss, val_acc)

    return depth_results, kernel_results


# %% 可视化模块
def visualize_results(depth_results, kernel_results):
    """可视化对比实验结果"""
    plt.figure(figsize=(14, 6))

    # 网络深度对比
    plt.subplot(1, 2, 1)
    for depth, (loss, acc) in depth_results.items():
        plt.plot(acc, label=f'深度={depth}')
        plt.plot(loss, label=f'深度={depth}')
    plt.title('不同网络深度验证准确率和损失')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim((0,1))
    plt.legend()

    # 卷积核对比
    plt.subplot(1, 2, 2)
    for ks, (loss, acc) in kernel_results.items():
        plt.plot(acc, label=f'卷积核={ks}x{ks}')
        plt.plot(loss, label=f'卷积核={ks}x{ks}')
    plt.title('不同卷积核验证准确率和损失')
    plt.xlabel('Epoch')
    plt.ylim((0, 1))
    plt.legend()

    plt.tight_layout()
    plt.show()


# %% 测试评估模块
def evaluate_model(model, test_loader):
    """测试集评估与混淆矩阵"""
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
        print(all_labels)
        print(all_preds)
    # 计算准确率
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\n测试集准确率: {accuracy:.4f}")

    # 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=range(10), yticklabels=range(10))
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.show()


# %% 主程序
if __name__ == "__main__":
    # 执行对比实验
    depth_res, kernel_res = run_comparison_experiments()

    # 可视化对比结果
    visualize_results(depth_res, kernel_res)

    # 训练最佳模型
    print("\n正在训练最佳配置模型...")
    best_model = FlexibleCNN(depth=3, kernel_size=3)
    train_loss, val_acc = train_model(best_model, train_loader, val_loader, epochs=20)

    # 最终评估
    evaluate_model(best_model, test_loader)