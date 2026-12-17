#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum):
    # 预测模式：用累计的移动统计量
    if not torch.is_grad_enabled():
        X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        if X.dim() == 2:                       # 全连接层：[batch, feature]
            mean = X.mean(dim=0)
            var = ((X - mean) ** 2).mean(dim=0)
        else:                                  # 卷积层：[batch, channel, h, w]
            mean = X.mean(dim=(0, 2, 3), keepdim=True)      # ★ 对 batch/高/宽求均值
            var = ((X - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)

        X_hat = (X - mean) / torch.sqrt(var + eps)

        # 更新移动平均（给预测用）
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var  = momentum * moving_var  + (1.0 - momentum) * var

    Y = gamma * X_hat + beta
    return Y, moving_mean.data, moving_var.data


# In[3]:


X = torch.stack([torch.randn(4, 28, 28) + 5, torch.randn(4, 28, 28) - 3], dim=1)

# ★ 形状必须是 [1, C, 1, 1]，才能按通道广播
gamma = torch.ones(1, 2, 1, 1)
beta = torch.zeros(1, 2, 1, 1)
moving_mean = torch.zeros(1, 2, 1, 1)
moving_var = torch.ones(1, 2, 1, 1)

Y, mm, mv = batch_norm(X, gamma, beta, moving_mean, moving_var, eps=1e-5, momentum=0.9)

print("规范化后均值:", Y.mean(dim=(0, 2, 3)))
print("规范化后标准差:", Y.std(dim=(0, 2, 3)))
print("累计 moving_mean 形状:", mm.shape)


# In[4]:


bn = nn.BatchNorm2d(num_features=6)      # 6 就是通道数
X = torch.randn(8, 6, 28, 28)            # [batch, channel, h, w]
Y = bn(X)
print("输出形状:", Y.shape)               # [8, 6, 28, 28]，尺寸不变
print("输出均值:", Y.mean(dim=(0,2,3)))   # 全 0
print("输出标准差:", Y.std(dim=(0,2,3)))  # 全 1
print("γ (weight):", bn.weight.shape)     # [6]，初始全 1
print("β (bias):", bn.bias.shape)         # [6]，初始全 0
print("running_mean:", bn.running_mean.shape)   # [6]，训练时累积


# In[7]:


def run(use_bn, lr=1.0, epochs=10, momentum=0.0):
    net = make_net(use_bn).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    loss_fn = nn.CrossEntropyLoss()
    n, bs = X_all.shape[0], 128
    accs, last_loss = [], 0.0

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss = loss_fn(net(X_all[idx]), y_all[idx])
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
            last_loss = loss.item()

        net.eval()
        with torch.no_grad():
            te = (net(X_te).argmax(1) == y_te).float().mean().item()
        accs.append(te)
        flag = "  ⚠️ loss 异常" if (torch.isnan(torch.tensor(last_loss)) or last_loss > 10) else ""
        print(f"  epoch {ep+1:2d} | 损失 {total/n:.4f} | 测试 {te:.4f}{flag}")

    return accs


print("【无 BatchNorm, lr=1.0, 无 momentum】")
a1 = run(use_bn=False, lr=1.0, momentum=0.0)

print("\n【有 BatchNorm, lr=1.0, 无 momentum】")
a2 = run(use_bn=True, lr=1.0, momentum=0.0)

print(f"\n无BN 最终 {a1[-1]:.4f} | 有BN 最终 {a2[-1]:.4f}")


# In[9]:


net_bn = make_net(True)
net_no = make_net(False)
print(f"无BN: {sum(p.numel() for p in net_no.parameters()):,}")
print(f"有BN: {sum(p.numel() for p in net_bn.parameters()):,}")
print(f"BN 额外参数: {sum(p.numel() for p in net_bn.parameters()) - sum(p.numel() for p in net_no.parameters()):,}")


# In[ ]:




