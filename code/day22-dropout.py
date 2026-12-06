#!/usr/bin/env python
# coding: utf-8

# In[12]:


import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

transform = transforms.ToTensor()

train_set = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

# 只取 2000 个训练样本（延续昨天的设置，容易制造过拟合）
train_set = Subset(train_set, list(range(2000)))

train_iter = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
test_iter = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)
print(f"训练 batch 数 {len(train_iter)} | 测试 batch 数 {len(test_iter)}")


# In[13]:


import torch
from torch import nn

def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1                    # 参数合法性检查
    if dropout == 1:                            # 全丢
        return torch.zeros_like(X)
    if dropout == 0:                            # 不丢
        return X
    # rand 生成 [0,1) 均匀分布；大于 p 的保留（概率 1-p）
    mask = (torch.rand(X.shape) > dropout).float()
    return mask * X / (1.0 - dropout)            # 缩放补偿，保持期望不变


# In[14]:


X = torch.arange(16, dtype=torch.float32).reshape(4, 4)
print("原始 X:\n", X)

for p in [0.0, 0.5, 1.0]:
    out = dropout_layer(X, p)
    print(f"\ndropout={p} 输出（保留比例 {1-p:.1f}）:")
    print(out)


# In[15]:


print("\n=== 连续 3 次不同掩码（p=0.5）===")
for i in range(3):
    print(f"第 {i+1} 次:\n", dropout_layer(X, 0.5))


# In[16]:


torch.manual_seed(0)
X = torch.ones(10000, 1)              # 10000 个 1
for p in [0.2, 0.5, 0.8]:
    out = dropout_layer(X, p)
    print(f"p={p} | 保留比例 {1-p:.1f} | 输出均值 {out.mean():.3f} | 保留个数 {(out>0).sum().item()}")


# In[17]:


def get_net(dropout_p=0.0):
    if dropout_p > 0:
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(dropout_p),   # 隐藏层后加 dropout
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout_p),   # 第二隐藏层
            nn.Linear(256, 10)
        )
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10)
    )


# In[18]:


def accuracy(net, data_iter):
    net.eval()                                  # ★ 必须切 eval，否则 dropout 还在随机丢
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in data_iter:
            correct += (net(X).argmax(dim=1) == y).sum().item()
            total += y.numel()
    return correct / total

def train(net, train_iter, test_iter, lr=0.1, num_epochs=50):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=0)
    for epoch in range(num_epochs):
        net.train()                             # ★ 训练模式：dropout 生效
        for X, y in train_iter:
            optimizer.zero_grad()
            loss_fn(net(X), y).backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0:
            tr, te = accuracy(net, train_iter), accuracy(net, test_iter)
            print(f"  epoch {epoch+1:3d} | 训练 {tr:.4f} | 测试 {te:.4f} | 差距 {tr-te:+.4f}")


# In[19]:


print("【无 dropout】")
train(get_net(0.0), train_iter, test_iter)

print("\n【dropout=0.5】")
train(get_net(0.5), train_iter, test_iter)


# In[ ]:




