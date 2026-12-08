#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
from torch.nn import functional as F

class MLP(nn.Module):
    def __init__(self):
        super().__init__()                       # ★ 必须：初始化父类，建立 _modules 等机制
        self.hidden = nn.Linear(20, 256)         # 子层 1：注册为属性
        self.out = nn.Linear(256, 10)            # 子层 2

    def forward(self, X):                        # 定义"数据怎么流"
        return self.out(F.relu(self.hidden(X)))

net = MLP()
print(net)
X = torch.rand(2, 20)                            # 2 个样本，每个 20 维
print("输出形状:", net(X).shape)                  # 期望 [2, 10]


# In[2]:


class MySequential(nn.Module):
    def __init__(self, *args):
        super().__init__()
        for idx, module in enumerate(args):
            self._modules[str(idx)] = module     # 手动装进有序字典

    def forward(self, X):
        for block in self._modules.values():     # 按加入顺序依次调用
            X = block(X)
        return X

net2 = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
print(net2(X).shape)                             # [2, 10]，和 nn.Sequential 完全等价
print(net2._modules.keys())                      # odict_keys(['0', '1', '2'])


# In[3]:


net = MLP()

# ① 访问某一层的参数
print("hidde 层权重形状:", net.hidden.weight.shape)   # (256, 20)
print("输出层偏置:", net.out.bias.shape)              # (10,)

# ② 遍历全部参数（名字 + 张量）
for name, param in net.named_parameters():
    print(f"{name:15s} {str(tuple(param.shape)):12s} requires_grad={param.requires_grad}")

# ③ state_dict（保存模型时用的就是它）
print("\nstate_dict 的键:", list(net.state_dict().keys()))


# In[4]:


def init_normal(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, mean=0, std=0.01)   # 原地修改
        nn.init.zeros_(m.bias)

net.apply(init_normal)                                 # 对每个子模块执行一次
print("初始化后 hidden.weight 的均值:", net.hidden.weight.mean().item())
print("初始化后 hidden.bias 是否全 0:", bool((net.hidden.bias == 0).all()))


# In[5]:


shared = nn.Linear(8, 8)                              # 一个块对象

net3 = nn.Sequential(
    nn.Linear(4, 8), nn.ReLU(),
    shared, nn.ReLU(),                                # 第 1 次用
    shared, nn.ReLU(),                                # 第 2 次用（同一对象！）
    nn.Linear(8, 1)
)

print("是同一份参数吗:", net3[2].weight is net3[4].weight)   # True
print("参数总数:", len(list(net3.parameters())))             # 只有 6 个（不是 8 个）


# In[ ]:




