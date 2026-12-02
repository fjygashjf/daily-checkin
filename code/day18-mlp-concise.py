#!/usr/bin/env python
# coding: utf-8

# In[6]:


import torch
from torch import nn
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader

# 数据变换：图片 → 张量 → 拉平成 784 维向量（784 = 28×28）
transform = transforms.ToTensor()

train_set = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform)

# num_workers=0 —— 你的 Windows 老坑，第 4 条坑位备忘
train_iter = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=0)
test_iter = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)


# In[7]:


net = nn.Sequential(
    nn.Flatten(),              # [batch, 1, 28, 28] → [batch, 784]
    nn.Linear(784, 256),       # 第一步：线性变换（相当于你手写的 W1·X + b1）
    nn.ReLU(),                 # 第二步：激活（引入非线性）
    nn.Linear(256, 10)         # 第三步：输出 10 类的得分（logits）
)


# In[8]:


loss_fn = nn.CrossEntropyLoss()          # 内部含 softmax，吃 logits
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)


# In[9]:


for epoch in range(5):
    total_loss = 0.0
    for X, y in train_iter:
        optimizer.zero_grad()            # ① 清空上一步的梯度
        logits = net(X)                  # ② 前向：一条龙跑完 Flatten→Linear→ReLU→Linear
        loss = loss_fn(logits, y)        # ③ 算损失（mean 版，坑位备忘第 2 条安全）
        loss.backward()                  # ④ 反向：自动算所有参数的梯度
        optimizer.step()                 # ⑤ 更新所有参数
        total_loss += loss.item()
    print(f"epoch {epoch+1}: 平均损失 {total_loss/len(train_iter):.4f}")


# In[10]:


correct, total = 0, 0
with torch.no_grad():                    # 测试不需要梯度，省内存提速
    for X, y in test_iter:
        logits = net(X)
        pred = logits.argmax(dim=1)      # 每行取最大值的下标 = 预测类别
        correct += (pred == y).sum().item()
        total += y.numel()
print(f"测试集准确率: {correct/total:.4f}")


# In[ ]:




