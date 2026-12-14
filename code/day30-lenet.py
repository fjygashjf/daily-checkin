#!/usr/bin/env python
# coding: utf-8

# In[1]:


import time
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("设备:", device)

transform = transforms.ToTensor()          # [1,28,28]，通道维保留，不拉平
train_set = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

train_iter = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=0)
test_iter = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)
print(f"batch 数：训练 {len(train_iter)}，测试 {len(test_iter)}")


# In[2]:


X = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
print("原始 4×4:")
print(X)

pool2d = nn.MaxPool2d(2)                  # 2×2 窗口，默认步幅=窗口大小
print("\n最大池化 2×2 →", pool2d(X).shape)
print(pool2d(X))

pool2d = nn.MaxPool2d(kernel_size=3, padding=1, stride=2)   # 各种参数组合
print("\nMaxPool(k=3,p=1,s=2) →", pool2d(X).shape)

pool2d = nn.AvgPool2d(2)
print("\n平均池化 2×2 →")
print(pool2d(X))


# In[3]:


net = nn.Sequential(
    # 第 1 个卷积块：1 → 6 通道，28×28 保持
    nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),                    # 28 → 14

    # 第 2 个卷积块：6 → 16 通道
    nn.Conv2d(6, 16, kernel_size=5), nn.Sigmoid(),            # 14 → 10
    nn.AvgPool2d(kernel_size=2, stride=2),                    # 10 → 5

    # 分类头：3 层全连接
    nn.Flatten(),                                             # [16,5,5] → 400
    nn.Linear(16 * 5 * 5, 120), nn.Sigmoid(),
    nn.Linear(120, 84), nn.Sigmoid(),
    nn.Linear(84, 10)
)

# 验证结构
X = torch.rand(size=(1, 1, 28, 28))
for layer in net:
    X = layer(X)
    print(layer.__class__.__name__, '输出形状:', tuple(X.shape))


# In[7]:


def accuracy(net, data_iter):
    dev = next(net.parameters()).device
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for X, y in data_iter:
            X, y = X.to(dev), y.to(dev)
            correct += (net(X).argmax(dim=1) == y).sum().item()
            total += y.numel()
    return correct / total

net = net.to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.05)     # ★ LeNet 需要较大的 lr
num_epochs = 20

if device.type == 'cuda':
    torch.cuda.synchronize()
t0 = time.perf_counter()

for epoch in range(num_epochs):
    net.train()
    total_loss = 0.0
    for X, y in train_iter:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(net(X), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.numel()

    tr = accuracy(net, train_iter)
    te = accuracy(net, test_iter)
    print(f"epoch {epoch+1:2d} | 损失 {total_loss/len(train_set):.4f} | 训练 {tr:.4f} | 测试 {te:.4f}")

if device.type == 'cuda':
    torch.cuda.synchronize()
print(f"\n总用时: {time.perf_counter() - t0:.2f} 秒")


# In[8]:


import matplotlib.pyplot as plt

# 取一个测试 batch，找出预测错的样本
net.eval()
X_batch, y_batch = next(iter(test_iter))
X_batch, y_batch = X_batch.to(device), y_batch.to(device)
with torch.no_grad():
    preds = net(X_batch).argmax(dim=1)

wrong = (preds != y_batch).nonzero(as_tuple=True)[0][:6]    # 前 6 个错例

names = ['T恤', '裤子', '套头衫', '连衣裙', '外套',
         '凉鞋', '衬衫', '运动鞋', '包', '短靴']

fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for ax, idx in zip(axes.flat, wrong):
    ax.imshow(X_batch[idx].cpu().squeeze(), cmap='gray')
    ax.set_title(f"真:{names[y_batch[idx]]}\n预测:{names[preds[idx]]}", fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.show()


# In[ ]:




