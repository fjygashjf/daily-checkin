#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

x = torch.arange(8).reshape(2, 4)
torch.save(x, 'x-file')              # 存到当前目录
x2 = torch.load('x-file')            # 读回来

print("原张量:\n", x)
print("读回张量:\n", x2)
print("是否完全相同:", torch.equal(x, x2))    # True


# In[2]:


# 可以存任意嵌套结构
data = {'x': x, 'y': x + 1, 'name': 'day26'}
torch.save(data, 'data-dict.pt')

loaded = torch.load('data-dict.pt')
print("键:", list(loaded.keys()))
print("name:", loaded['name'])
print("y 是否等于 x+1:", torch.equal(loaded['y'], x + 1))


# In[3]:


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, X):
        return self.out(torch.relu(self.hidden(X)))

net = MLP()
X = torch.rand(2, 20)

# ① 保存参数
torch.save(net.state_dict(), 'mlp.params')
print("已保存，键:", list(net.state_dict().keys()))

# ② 新建一个"同结构"的空模型（此时参数是随机初始化的，和 net 不同）
clone = MLP()
before = (clone(X) - net(X)).abs().max().item()
print(f"加载前，两个模型的输出最大差异: {before:.4f}")     # 应该 > 0

# ③ 把保存的参数填进去
clone.load_state_dict(torch.load('mlp.params'))

after = (clone(X) - net(X)).abs().max().item()
print(f"加载后，两个模型的输出最大差异: {after:.2e}")      # 应该 ≈ 0


# In[4]:


# 场景 1：结构不同 —— 少了一层
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(20, 10)      # 只有一层，键名对不上 net 的 hidden/out
    def forward(self, X):
        return self.out(X)

try:
    TinyNet().load_state_dict(torch.load('mlp.params'))
except RuntimeError as e:
    print("【结构不匹配】报错类型:", type(e).__name__)
    print("报错摘要:", str(e).split('\n')[0])

# 场景 2：strict=False —— 允许部分加载
tiny = TinyNet()
missing, unexpected = tiny.load_state_dict(torch.load('mlp.params'), strict=False)
print("\n【strict=False】")
print("缺失的键:", missing)
print("多余的键:", unexpected)


# In[5]:


def save_checkpoint(net, optimizer, epoch, path):
    torch.save({
        'epoch': epoch,
        'model_state': net.state_dict(),
        'optimizer_state': optimizer.state_dict(),
    }, path)
    print(f"checkpoint 已保存到 {path}")

def load_checkpoint(net, optimizer, path):
    ckpt = torch.load(path)
    net.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    print(f"已恢复到第 {ckpt['epoch']} 个 epoch")
    return ckpt['epoch']

# 演示
opt = torch.optim.SGD(net.parameters(), lr=0.1)
save_checkpoint(net, opt, epoch=17, path='ckpt-day26.pt')

clone2 = MLP()
opt2 = torch.optim.SGD(clone2.parameters(), lr=0.1)
load_checkpoint(clone2, opt2, 'ckpt-day26.pt')


# In[ ]:




