#!/usr/bin/env python
# coding: utf-8

# In[2]:


import torch
from torch import nn

def grad_through_T(w, T):
    """从 h0 出发滚 T 步，返回 (h_T, dL/dh0)"""
    h0 = torch.tensor(1.0, requires_grad=True)   # ← 叶子张量，单独留一个名字
    h = h0                                       # h 可以随便被覆盖
    for _ in range(T):
        h = torch.tanh(w * h)
    h.backward()                                 # 对最终 h 求导，反传到 h0
    return h.item(), h0.grad.item()              # ← 取 h0.grad

print(f"{'w':>6}{'T':>5}{'h_T':>12}{'|dL/dh0|':>14}")
print("-" * 38)
for w in [0.5, 0.9, 1.0, 1.5]:
    for T in [1, 10, 50, 100]:
        hT, g = grad_through_T(w, T)
        print(f"{w:>6}{T:>5}{hT:>12.6f}{abs(g):>14.3e}")
    print()


# In[3]:


torch.manual_seed(0)

def matrix_bptt(spectral_radius, T, H=16):
    """构造一个谱半径 = spectral_radius 的随机方阵 W，滚 T 步，返回 dL/dh0 的范数"""
    A = torch.normal(0, 1, (H, H))
    # 把 A 缩放到指定谱半径：A * (target / 当前最大奇异值)
    s = torch.linalg.matrix_norm(A, ord=2)
    W = A * (spectral_radius / s)

    h0 = torch.ones(H, requires_grad=True)
    h = h0
    for _ in range(T):
        h = torch.tanh(h @ W)
    loss = h.sum()
    loss.backward()
    return h0.grad.norm().item()


print(f"{'谱半径':>8}{'T=10':>14}{'T=30':>14}{'T=60':>14}")
print("-" * 52)
for rho in [0.5, 0.9, 1.0, 1.2]:
    row = [matrix_bptt(rho, T) for T in [10, 30, 60]]
    print(f"{rho:>8}" + "".join(f"{v:>14.3e}" for v in row))

print("\n注：W 用 2-范数（最大奇异值）缩放近似谱半径；ΠW 的实际增长率由特征值决定")


# In[4]:


theta = 1.0
for raw_norm in [0.2, 1.0, 5.0, 50.0, 500.0]:
    scale = min(1.0, theta / raw_norm)          # 裁剪缩放因子
    print(f"原始范数 {raw_norm:>7.1f} → 缩放 {scale:6.3f} → 有效步长 ≈ lr × {scale:6.3f}")

print("\n若 lr = 0.5：")
for raw_norm in [5.0, 50.0, 500.0]:
    eff = 0.5 * min(1.0, theta / raw_norm)
    print(f"  范数 {raw_norm:>6.1f} 时，实际步长只有 {eff:.4f}（相当于 lr 自动降了 {0.5/eff:.0f} 倍）")


# In[ ]:




