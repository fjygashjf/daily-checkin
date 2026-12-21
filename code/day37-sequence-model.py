#!/usr/bin/env python
# coding: utf-8

# In[2]:


import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

T = 1000                                              # 总时间步数
time = torch.arange(1, T + 1, dtype=torch.float32)    # 时间轴 1..1000
x = torch.sin(0.01 * time) + torch.normal(0, 0.2, (T,))  # 正弦 + 噪声

plt.figure(figsize=(10, 3))
plt.plot(time.numpy(), x.numpy(), label='data')
plt.plot(time.numpy(), torch.sin(0.01 * time).numpy(), '--', label='sin (无噪声)')
plt.legend()
plt.show()
print("x 的形状:", x.shape, "| 前 8 个值:", x[:8].round(decimals=3).tolist())


# In[3]:


tau = 4                                                # 回看步数（超参数）
features = torch.zeros((T - tau, tau))                 # 形状 [996, 4]
for i in range(tau):
    features[:, i] = x[i : T - tau + i]                # 第 i 列 = 滞后 i 步
labels = x[tau:].reshape((-1, 1))                      # 形状 [996, 1]

print("features:", features.shape, "labels:", labels.shape)
print("\n前 3 行核对（每行 4 个特征 → 1 个标签）:")
for j in range(3):
    print(f"  X={features[j].tolist()}  →  y={labels[j].item():.4f}")


# In[4]:


dataset = TensorDataset(features, labels)
data_iter = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

X_batch, y_batch = next(iter(data_iter))
print("一个 batch 的 X:", X_batch.shape, " y:", y_batch.shape)

# 训练集只取前 600 个样本（前 600 步），后面留作测试
n_train = 600
train_iter = DataLoader(TensorDataset(features[:n_train], labels[:n_train]),
                        batch_size=16, shuffle=True, num_workers=0)
print("训练样本数:", n_train, "| 测试样本数:", len(dataset) - n_train)


# In[5]:


net = nn.Sequential(
    nn.Linear(tau, 10), nn.ReLU(),
    nn.Linear(10, 10), nn.ReLU(),
    nn.Linear(10, 1),
)

def train_net(net, train_iter, epochs=20, lr=0.01):
    loss_fn = nn.MSELoss()
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(epochs):
        total, n = 0.0, 0
        for X, y in train_iter:
            trainer.zero_grad()
            l = loss_fn(net(X), y)
            l.backward()
            trainer.step()
            total += l.item() * len(y)
            n += len(y)
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch+1:2d}, 平均 MSE {total / n:.4f}")

train_net(net, train_iter, epochs=20, lr=0.01)


# In[6]:


# Cell 5 —— 单步预测：用真实的历史值预测下一步，画图对照
with torch.no_grad():
    onestep_preds = net(features)                    # 全部 996 个样本都预测一遍

plt.figure(figsize=(10, 3.5))
plt.plot(time.numpy(), x.numpy(), label='data（真实）')
plt.plot(time[tau:].numpy(), onestep_preds.numpy(), '--', label='1-step preds（预测）')
plt.xlim([tau, T])
plt.legend()
plt.show()

# 抽头几个点看误差
print("前 5 个样本预测 vs 真实：")
for j in range(5):
    print(f"  预测 {onestep_preds[j].item():.4f} | 真实 {labels[j].item():.4f}")


# In[7]:


def multistep_preds(net, start_true, tau, k):
    """start_true: 长度 >= tau 的真实值（作为起点），返回长度 k 的预测列表"""
    feats = start_true[:tau].reshape(1, tau).clone()   # [1, tau]
    outs = []
    with torch.no_grad():
        for _ in range(k):
            p = net(feats)                             # [1, 1]
            outs.append(p.item())
            feats = torch.cat([feats[:, 1:], p], dim=1)  # 窗口右移一位
    return outs

start = 600                                            # 从第 600 步开始往后预测
ks = [1, 4, 16, 64]
print(f"{'k':>4}{'MSE':>12}")
print("-" * 16)
for k in ks:
    pred = torch.tensor(multistep_preds(net, x[start:], tau, k))
    truth = x[start + tau : start + tau + k]           # 对应的真实值
    mse = ((pred - truth) ** 2).mean().item()
    print(f"{k:>4}{mse:>12.5f}")

# 画 64 步预测的效果
k = 64
pred64 = multistep_preds(net, x[start:], tau, k)
plt.figure(figsize=(10, 3.5))
plt.plot(range(start, start + k + tau), x[start:start + k + tau].numpy(), label='data（真实）')
plt.plot(range(start + tau, start + tau + k), pred64, '--', label='64-step preds')
plt.legend()
plt.show()


# In[ ]:




