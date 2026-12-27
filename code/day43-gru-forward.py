#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

def get_params_gru(vocab_size, num_hiddens, device):
    """GRU 的参数：3 组输入矩阵 + 3 组循环矩阵 + 3 个 bias"""
    num_inputs = vocab_size
    def normal(shape):
        return torch.normal(0, 0.01, size=shape, device=device)
    def three():
        return (normal((num_inputs, num_hiddens)),     # W_x?
                normal((num_hiddens, num_hiddens)),    # W_h?
                torch.zeros(num_hiddens, device=device))  # b_?
    W_xr, W_hr, b_r = three()      # 重置门
    W_xz, W_hz, b_z = three()      # 更新门
    W_xh, W_hh, b_h = three()      # 候选状态
    W_hq = normal((num_hiddens, vocab_size))
    b_q  = torch.zeros(vocab_size, device=device)
    params = [W_xr, W_hr, b_r, W_xz, W_hz, b_z, W_xh, W_hh, b_h, W_hq, b_q]
    for p in params:
        p.requires_grad_(True)
    return params


def init_gru_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device),)


def gru(inputs, state, params):
    """inputs: [T, batch, V] 已经 one-hot；返回 (输出 [T*batch, V], 最终状态)"""
    W_xr, W_hr, b_r, W_xz, W_hz, b_z, W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs = []
    for X in inputs:
        R = torch.sigmoid(X @ W_xr + H @ W_hr + b_r)          # 重置门
        Z = torch.sigmoid(X @ W_xz + H @ W_hz + b_z)          # 更新门
        H_tilde = torch.tanh(X @ W_xh + (R * H) @ W_hh + b_h) # 候选状态
        H = Z * H + (1 - Z) * H_tilde                          # 关键：加法混合
        outputs.append(H @ W_hq + b_q)
    return torch.cat(outputs, dim=0), (H,)


# 小规模自检
torch.manual_seed(0)
device = torch.device('cpu')
V, H_d, T, B = 28, 16, 5, 2
params_gru = get_params_gru(V, H_d, device)
X_demo = torch.zeros(T, B, V)
X_demo[:, :, 3] = 1.0                      # one-hot 的 'd'
state = init_gru_state(B, H_d, device)
out, state = gru(X_demo, state, params_gru)
print(f"输出 {tuple(out.shape)} 应为 [{T*B}, {V}] | 最终状态 {tuple(state[0].shape)}")


# In[2]:


import torch.nn as nn

V, H_d = 28, 32
rnn_ref  = nn.RNN(V, H_d, num_layers=1)
gru_ref  = nn.GRU(V, H_d, num_layers=1)
lstm_ref = nn.LSTM(V, H_d, num_layers=1)

def count(m):
    return sum(p.numel() for p in m.parameters())

print(f"{'模型':<10}{'参数':>8}{'公式':<34}")
print("-" * 52)
print(f"{'RNN':<10}{count(rnn_ref):>8}  {'H*V + H*H + 2H':<34}")
print(f"{'GRU':<10}{count(gru_ref):>8}  {'3*(H*V + H*H + 2H)':<34}")
print(f"{'LSTM':<10}{count(lstm_ref):>8}  {'4*(H*V + H*H + 2H)':<34}")

print("\nnn.RNN 的参数名：", [n for n, _ in rnn_ref.named_parameters()])
print("nn.GRU 的参数名：", [n for n, _ in gru_ref.named_parameters()])
print("nn.LSTM 的参数名：", [n for n, _ in lstm_ref.named_parameters()])

print(f"\n手写 GRU 参数量: {sum(p.numel() for p in params_gru)}（V=28, H=16）")
print(f"同规模 RNN      : {V*H_d + H_d*H_d + H_d + H_d*V + V}（V=28, H=32，仅参考）")


# In[3]:


torch.manual_seed(1)
V, H_d, B = 28, 8, 2
params_z1 = get_params_gru(V, H_d, 'cpu')

# 把更新门的 bias 设成很大 → sigmoid(big) ≈ 1
with torch.no_grad():
    params_z1[5] += 20.0          # b_z（第 6 个参数是 b_z）

state = init_gru_state(B, H_d, 'cpu')
H0 = state[0].clone()
X_seq = torch.zeros(10, B, V)
outs = []
for t in range(10):
    out, state = gru(X_seq[t:t+1], state, params_z1)
    outs.append((state[0] - H0).abs().max().item())

print("每步 H_t 与 H_0 的最大差异（Z≈1 时应≈0）:")
for t, d in enumerate(outs, 1):
    print(f"  t={t:2d}  max|H_t - H_0| = {d:.2e}")


# In[4]:


import torch

def grad_recurrence(kind, w=0.9, z=0.99, T=100, h0=0.5):
    h = torch.tensor(h0, requires_grad=True)
    hh = h
    for _ in range(T):
        if kind == 'rnn':
            hh = torch.tanh(w * hh)                    # 纯 RNN
        else:
            hh = z * hh + (1 - z) * torch.tanh(w * hh) # 门控（Z 固定为 z）
    hh.backward()
    return h.grad.item()


print(f"{'T':>4}{'RNN(w=0.9)':>14}{'GRU(z=0.5)':>14}{'GRU(z=0.9)':>14}{'GRU(z=0.99)':>14}")
print("-" * 62)
for T in [10, 30, 60, 100]:
    a = grad_recurrence('rnn', T=T)
    b = grad_recurrence('gru', z=0.5,  T=T)
    c = grad_recurrence('gru', z=0.9,  T=T)
    d = grad_recurrence('gru', z=0.99, T=T)
    print(f"{T:>4}{abs(a):>14.3e}{abs(b):>14.3e}{abs(c):>14.3e}{abs(d):>14.3e}")


# In[ ]:




