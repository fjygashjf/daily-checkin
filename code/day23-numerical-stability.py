#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

def make_net(num_layers, scale):
    """num_layers 个隐藏层，权重用 N(0, scale) 初始化"""
    layers = []
    for _ in range(num_layers):
        lin = nn.Linear(256, 256)
        with torch.no_grad():
            lin.weight.normal_(0, scale)     # 手动指定初始化尺度
            lin.bias.zero_()
        layers.append(lin)
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)

X = torch.randn(256, 256)    # 一个 batch：256 个样本，每个 256 维

print(f"{'scale':>7} | {'输出幅度':>10} | {'梯度范数':>12}")
print("-" * 38)
for scale in [0.01, 0.05, 0.1, 0.2, 0.5]:
    net = make_net(50, scale)                      # 50 层深网络
    out = net(X)
    loss = out.sum()
    loss.backward()                                # 反向传播，算梯度
    # 把所有参数的梯度范数加起来，衡量"梯度有多大"
    gnorm = sum(p.grad.norm().item() for p in net.parameters() if p.grad is not None)
    print(f"{scale:>7.2f} | {out.abs().mean():>10.6f} | {gnorm:>12.4e}")


# In[ ]:




