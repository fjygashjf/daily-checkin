#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

# 真实的“规律”：一个三次多项式 y = 5 + 1.2x - 3.4x²/2 + 5.6x³/6
def true_fn(x):
    return 5 + 1.2*x - 3.4*x**2/2 + 5.6*x**3/6

np.random.seed(0)                       # 固定随机种子，保证每次结果一样
n_train, n_test = 100, 100

# 训练集：在 [-3, 3] 上均匀取点，再叠加高斯噪声（模拟“噪声”）
x_train = np.random.uniform(-3, 3, size=n_train)
y_train = true_fn(x_train) + np.random.normal(0, 0.3, size=n_train)   # 噪声标准差 0.3

# 测试集：另一个种子生成，模型没见过
x_test = np.random.uniform(-3, 3, size=n_test)
y_test = true_fn(x_test) + np.random.normal(0, 0.3, size=n_test)


# In[2]:


def fit_poly(degree, x, y):
    # np.polyfit 做最小二乘拟合，返回 degree 次多项式的系数
    coef = np.polyfit(x, y, degree)
    return np.poly1d(coef)              # 返回一个可直接调用的多项式函数

def mse(fn, x, y):
    return np.mean((fn(x) - y) ** 2)    # 均方误差：误差平方的平均

results = {}
for d in [1, 3, 10]:
    f = fit_poly(d, x_train, y_train)   # 只在训练集上拟合！
    results[d] = (mse(f, x_train, y_train), mse(f, x_test, y_test))
    print(f"多项式次数 {d:2d} | 训练 MSE {results[d][0]:8.4f} | 测试 MSE {results[d][1]:8.4f}")


# In[3]:


xs = np.linspace(-3, 3, 200)            # 画图的横轴：200 个稠密点
plt.figure(figsize=(12, 4))

for i, d in enumerate([1, 3, 10], 1):
    plt.subplot(1, 3, i)
    plt.scatter(x_train, y_train, s=8, alpha=0.5, label='训练数据')   # 散点：带噪声的样本
    plt.plot(xs, true_fn(xs), 'g--', label='真实规律')                # 绿虚线：上帝视角
    plt.plot(xs, fit_poly(d, x_train, y_train)(xs), 'r-', label=f'{d}次拟合')  # 红线：模型
    plt.ylim(-20, 20)
    plt.title(f'degree={d}')
    plt.legend(fontsize=8)

plt.tight_layout()
plt.show()


# In[4]:


print("=== 固定 3 次多项式，改变训练样本量 ===")
for n in [5, 20, 100]:
    idx = np.random.choice(len(x_train), n, replace=False)   # 随机抽 n 个样本
    f = fit_poly(3, x_train[idx], y_train[idx])
    print(f"训练样本 {n:3d} | 测试 MSE {mse(f, x_test, y_test):8.4f}")


# In[ ]:




