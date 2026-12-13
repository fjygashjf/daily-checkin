#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

def comp_conv2d(conv2d, X):
    """辅助函数：把 2D 图补上 batch 和 channel 维，卷完再脱掉"""
    X = X.reshape((1, 1) + X.shape)          # [8,8] → [1,1,8,8]
    Y = conv2d(X)
    return Y.reshape(Y.shape[2:])            # [1,1,h,w] → [h,w]

X = torch.rand(size=(8, 8))

# 情况 1：k=3, p=1, s=1
conv = nn.Conv2d(1, 1, kernel_size=3, padding=1)
print("k=3, p=1 →", comp_conv2d(conv, X).shape)      # 期望 torch.Size([8, 8])

# 情况 2：k=(5,3), p=(2,1) —— 长宽不同的核，各自配填充
conv = nn.Conv2d(1, 1, kernel_size=(5, 3), padding=(2, 1))
print("k=(5,3), p=(2,1) →", comp_conv2d(conv, X).shape)   # 期望 [8, 8]


# In[2]:


# 情况 3：k=3, p=1, s=2
conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=2)
print("k=3, p=1, s=2 →", comp_conv2d(conv, X).shape)     # 期望 [4, 4]

# 情况 4：k=(3,5), p=(0,1), s=(3,4) —— 极端不对称
conv = nn.Conv2d(1, 1, kernel_size=(3, 5), padding=(0, 1), stride=(3, 4))
print("k=(3,5), p=(0,1), s=(3,4) →", comp_conv2d(conv, X).shape)   # 期望 [2, 2]


# In[3]:


def corr2d(X, K):
    h, w = K.shape
    Y = torch.zeros((X.shape[0]-h+1, X.shape[1]-w+1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i+h, j:j+w] * K).sum()
    return Y

def corr2d_multi_in(X, K):
    """多输入通道：每个通道分别卷积，然后相加"""
    return sum(corr2d(x, k) for x, k in zip(X, K))     # ★ zip 配对 + sum 累加

X = torch.tensor([[[0.0,1.0,2.0],[3.0,4.0,5.0],[6.0,7.0,8.0]],
                  [[1.0,2.0,3.0],[4.0,5.0,6.0],[7.0,8.0,9.0]]])   # 2 通道 3×3
K = torch.tensor([[[0.0,1.0],[2.0,3.0]],
                  [[1.0,2.0],[3.0,4.0]]])                          # 2 个核

print(corr2d_multi_in(X, K))


# In[4]:


def corr2d_multi_in_out(X, K):
    """K 是 [核个数, 输入通道数, h, w]"""
    return torch.stack([corr2d_multi_in(X, k) for k in K], 0)   # ★ stack 沿新维度堆叠

K = torch.stack((K, K + 1, K + 2), 0)         # 3 个核，形状 [3, 2, 2, 2]
print("K 的形状:", K.shape)
print("输出形状:", corr2d_multi_in_out(X, K).shape)   # 期望 [3, 2, 2]


# In[5]:


def corr2d_multi_in_out_1x1(X, K):
    c_i, h, w = X.shape          # 输入通道、高、宽
    c_o = K.shape[0]             # 输出通道
    X = X.reshape((c_i, h * w))  # 每个通道拉平：[c_i, h*w]
    K = K.reshape((c_o, c_i))    # [c_o, c_i] —— 就是一个全连接权重矩阵！
    Y = torch.matmul(K, X)       # 矩阵乘法
    return Y.reshape((c_o, h, w))

X = torch.rand(3, 3, 3)                       # 3 通道 3×3
K = torch.rand(2, 3, 1, 1)                    # 2 输出通道，1×1 核
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)                # 用普通卷积算一遍
print("两者最大差异:", (Y1 - Y2).abs().max().item())   # 应该极小（1e-7 量级）


# In[6]:


def conv_params(c_in, c_out, k):
    return c_in * c_out * k * k + c_out      # 权重 + 偏置

for args in [(1, 1, 3), (3, 64, 3), (64, 64, 3), (256, 64, 1)]:
    c_in, c_out, k = args
    p = conv_params(*args)
    print(f"in={c_in:3d} out={c_out:3d} k={k} → {p:8,d} 参数")


# In[ ]:




