#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
from torch.nn import functional as F

class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()                    # 没有子层，但仍必须调父类

    def forward(self, X):
        return X - X.mean()                   # 每个元素减去全体均值

layer = CenteredLayer()
out = layer(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))
print("输出:", out)
print("输出均值:", out.mean().item())        # 应该 ≈ 0

print("参数个数:", len(list(layer.parameters())))   # 0 —— 不占任何参数


# In[2]:


class MyLinear(nn.Module):
    def __init__(self, in_units, units):
        super().__init__()
        # ★ 关键：用 nn.Parameter 包起来，才会被识别为"可学习参数"
        self.weight = nn.Parameter(torch.randn(in_units, units))
        self.bias = nn.Parameter(torch.randn(units,))

    def forward(self, X):
        return F.relu(torch.matmul(X, self.weight) + self.bias)

linear = MyLinear(5, 3)
print("weight 形状:", linear.weight.shape)    # torch.Size([5, 3])
print("bias 形状:", linear.bias.shape)        # torch.Size([3])
print("参数个数:", len(list(linear.parameters())))   # 2 个（weight + bias）

X = torch.rand(2, 5)
print("输出形状:", linear(X).shape)            # [2, 3]


# In[3]:


linear = MyLinear(5, 3)
y = linear(torch.rand(2, 5)).sum()
y.backward()
print("weight 梯度形状:", linear.weight.grad.shape)   # [5, 3]
print("bias 梯度形状:", linear.bias.grad.shape)       # [3]


# In[4]:


net = nn.Sequential(
    MyLinear(5, 8),
    CenteredLayer(),        # 无参数层也能直接放进去
    MyLinear(8, 1)
)

print(net)
print("总参数个数:", len(list(net.parameters())))    # 4（两个 MyLinear 各 2 个）
print("输出:", net(torch.rand(3, 5)).shape)          # [3, 1]


# In[5]:


lazy_net = nn.Sequential(
    nn.LazyLinear(256),      # 输入维度未知，先不分配
    nn.ReLU(),
    nn.LazyLinear(10)
)

print("初始化前 weight:", lazy_net[0].weight)          # UninitializedParameter
print("初始化前参数个数:", len(list(lazy_net.parameters())))   # 0（还没分配）

X = torch.rand(2, 20)                                   # 2 个样本，20 维
y = lazy_net(X)                                         # ★ 第一次前向，触发初始化
print("\n第一次前向后的 weight 形状:", lazy_net[0].weight.shape)   # [256, 20]
print("第一次前向后的 bias 形状:", lazy_net[2].weight.shape)       # [10, 256]
print("输出形状:", y.shape)                                       # [2, 10]


# In[ ]:




