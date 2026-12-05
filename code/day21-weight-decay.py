#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import transforms

transform = transforms.ToTensor()

train_set = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

# 只取前 2000 个训练样本 —— 数据少 = 容易过拟合（昨天刚验证过）
train_set = Subset(train_set, list(range(2000)))

train_iter = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
test_iter = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)


# In[2]:


def get_net():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 10)
    )

def train(net, train_iter, test_iter, weight_decay, lr=0.01, num_epochs=15):
    loss_fn = nn.CrossEntropyLoss()
    # ★ 核心：weight_decay 就是 L2 正则化的 λ
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(num_epochs):
        net.train()                                   # 训练模式
        for X, y in train_iter:
            optimizer.zero_grad()
            loss = loss_fn(net(X), y)
            loss.backward()
            optimizer.step()

        # 每个 epoch 都算训练/测试准确率，看两条曲线怎么走
        tr = accuracy(net, train_iter)
        te = accuracy(net, test_iter)
        print(f"  epoch {epoch+1:2d} | 训练 {tr:.4f} | 测试 {te:.4f} | 差距 {tr-te:+.4f}")

def accuracy(net, data_iter):
    net.eval()                                        # 评估模式
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in data_iter:
            pred = net(X).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / total


# In[3]:


print("="*50)
print("【基线】weight_decay = 0（无正则化）")
print("="*50)
net_base = get_net()
train(net_base, train_iter, test_iter, weight_decay=0.0)


# In[4]:


print("="*50)
print("【L2 正则】weight_decay = 0.001")
print("="*50)
net_l2 = get_net()
train(net_l2, train_iter, test_iter, weight_decay=0.001)


# In[5]:


print("="*50)
print("【过头】weight_decay = 0.1（λ 太大）")
print("="*50)
net_over = get_net()
train(net_over, train_iter, test_iter, weight_decay=0.1)


# In[6]:


# 手动分组：权重衰减，偏置不衰减
net = get_net()
decay_params, no_decay_params = [], []
for name, p in net.named_parameters():
    (no_decay_params if name.endswith('bias') else decay_params).append(p)

optimizer = torch.optim.SGD([
    {'params': decay_params, 'weight_decay': 0.001},
    {'params': no_decay_params, 'weight_decay': 0.0},
], lr=0.01)
print(f"衰减参数 {len(decay_params)} 个，不衰减 {len(no_decay_params)} 个")


# In[ ]:




