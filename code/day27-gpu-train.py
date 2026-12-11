#!/usr/bin/env python
# coding: utf-8

# In[1]:


import time
import torch
from torch import nn
import torchvision
from torchvision import transforms

# ========== 1. 数据加载（补上，上次缺的就是这段） ==========
transform = transforms.ToTensor()
train_set = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

# ========== 2. 把全部数据一次性搬进显存 ==========
# train_set.data 是原始 uint8 张量 [60000, 28, 28]，跳过 DataLoader
X_all = (train_set.data.reshape(-1, 784).float() / 255.0).to('cuda')
y_all = train_set.targets.to('cuda')
X_te = (test_set.data.reshape(-1, 784).float() / 255.0).to('cuda')
y_te = test_set.targets.to('cuda')

print("训练数据:", X_all.shape, X_all.device)
print("测试数据:", X_te.shape)
print("显存占用:", f"{torch.cuda.memory_allocated()/1024**2:.0f} MB")

# ========== 3. 模型定义（也要重新定义） ==========
def get_net():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 10)
    )

# ========== 4. 预载数据的训练函数 ==========
def train_preloaded(num_epochs=3, lr=0.1, bs=256):
    net = get_net().to('cuda')
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    n = X_all.shape[0]

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(num_epochs):
        net.train()
        perm = torch.randperm(n, device='cuda')      # 打乱索引也在 GPU 上
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            X, y = X_all[idx], y_all[idx]            # 纯 GPU 索引，零拷贝
            optimizer.zero_grad()
            loss_fn(net(X), y).backward()
            optimizer.step()

    torch.cuda.synchronize()
    t1 = time.perf_counter()

    net.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, X_te.shape[0], 1000):
            correct += (net(X_te[i:i+1000]).argmax(1) == y_te[i:i+1000]).sum().item()
    return t1 - t0, correct / X_te.shape[0]

# ========== 5. 跑 ==========
t_gpu2, acc = train_preloaded()
print(f"\nGPU（数据预载）3 epoch: {t_gpu2:.2f} 秒 | 准确率 {acc:.4f}")
print(f"对比：CPU 14.64 秒，GPU+DataLoader 27.87 秒")
print(f"相对 CPU 加速: {14.64 / t_gpu2:.1f} 倍")


# In[ ]:




