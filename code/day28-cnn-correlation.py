#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

def corr2d(X, K):
    """二维互相关运算：K 在 X 上滑动，每个位置做逐元素相乘求和"""
    h, w = K.shape                                  # 卷积核的高和宽
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))   # 输出尺寸
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i+h, j:j+w] * K).sum()   # ★ 取窗口 → 逐元素乘 → 求和
    return Y

# 用小例子验证手算结果
X = torch.tensor([[0.0, 1.0, 2.0],
                  [3.0, 4.0, 5.0],
                  [6.0, 7.0, 8.0]])
K = torch.tensor([[0.0, 1.0],
                  [2.0, 3.0]])
print(corr2d(X, K))


# In[2]:


# 造一张图：6×8 全白，中间 4 列涂黑
X = torch.ones((6, 8))
X[:, 2:6] = 0
print("原图:")
print(X)

# 垂直边缘检测核：左 - 右
K = torch.tensor([[1.0, -1.0]])
Y = corr2d(X, K)
print("\n卷积结果:")
print(Y)


# In[3]:


K_horizontal = torch.tensor([[1.0], [-1.0]])
print("\n水平核的结果（应该全是 0）:")
print(corr2d(X, K_horizontal))


# In[4]:


# 书上这个实验：让模型自己学出一个边缘检测核
X = torch.ones((6, 8))
X[:, 2:6] = 0
K = torch.tensor([[1.0, -1.0]])
Y = corr2d(X, K)                         # Y 是"正确答案"

X = X.reshape(1, 1, 6, 8)
Y = Y.reshape(1, 1, 6, 7)

conv2d = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)   # 只有 2 个参数！
lr = 3e-2

for i in range(20):
    Y_hat = conv2d(X)
    l = (Y_hat - Y) ** 2                 # 均方误差
    conv2d.zero_grad()
    l.sum().backward()
    conv2d.weight.data[:] -= lr * conv2d.weight.grad   # 手写 SGD 更新
    if (i + 1) % 5 == 0:
        print(f"epoch {i+1}, loss {l.sum().item():.4f}")

print("\n学到的卷积核:", conv2d.weight.data.reshape((1, 2)))


# In[5]:


def corr2d_multi_in(X, K):
    """多输入通道：每个输入通道和对应的核做互相关，然后相加"""
    return sum(corr2d(x, k) for x, k in zip(X, K))

X = torch.tensor([[[0.0, 1.0, 2.0],
                   [3.0, 4.0, 5.0],
                   [6.0, 7.0, 8.0]],
                  [[1.0, 2.0, 3.0],
                   [4.0, 5.0, 6.0],
                   [7.0, 8.0, 9.0]]])        # 2 个输入通道
K = torch.tensor([[[0.0, 1.0], [2.0, 3.0]],
                  [[1.0, 2.0], [3.0, 4.0]]])  # 对应 2 个核

print(corr2d_multi_in(X, K))


# In[6]:


# 全连接方案：224×224×3 的图 → 1000 类
fc_params = 224 * 224 * 3 * 1000
# 卷积方案：3 → 64 通道，3×3 核
conv_params = 3 * 64 * 3 * 3 + 64      # 权重 + 偏置

print(f"全连接一层: {fc_params:,} 个参数（约 {fc_params/1e6:.0f} 百万）")
print(f"卷积   一层: {conv_params:,} 个参数（约 {conv_params/1e3:.1f} 千）")
print(f"相差 {fc_params / conv_params:.0f} 倍")


# In[ ]:




