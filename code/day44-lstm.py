#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

def get_params_lstm(vocab_size, num_hiddens, device):
    num_inputs = vocab_size
    def normal(shape):
        return torch.normal(0, 0.01, size=shape, device=device)
    def three():
        return (normal((num_inputs, num_hiddens)),      # W_x?
                normal((num_hiddens, num_hiddens)),     # W_h?
                torch.zeros(num_hiddens, device=device))# b_?
    W_xi, W_hi, b_i = three()      # 输入门
    W_xf, W_hf, b_f = three()      # 遗忘门
    W_xo, W_ho, b_o = three()      # 输出门
    W_xc, W_hc, b_c = three()      # 候选记忆
    W_hq = normal((num_hiddens, vocab_size))
    b_q  = torch.zeros(vocab_size, device=device)
    params = [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o,
              W_xc, W_hc, b_c, W_hq, b_q]
    for p in params:
        p.requires_grad_(True)
    return params


def init_lstm_state(batch_size, num_hiddens, device):
    """注意：返回 (H, C) 两个张量，GRU 只有一个"""
    return (torch.zeros((batch_size, num_hiddens), device=device),
            torch.zeros((batch_size, num_hiddens), device=device))


def lstm(inputs, state, params):
    (W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o,
     W_xc, W_hc, b_c, W_hq, b_q) = params
    H, C = state
    outputs = []
    for X in inputs:
        I = torch.sigmoid(X @ W_xi + H @ W_hi + b_i)        # 输入门
        F = torch.sigmoid(X @ W_xf + H @ W_hf + b_f)        # 遗忘门
        O = torch.sigmoid(X @ W_xo + H @ W_ho + b_o)        # 输出门
        C_tilde = torch.tanh(X @ W_xc + H @ W_hc + b_c)     # 候选记忆
        C = F * C + I * C_tilde                              # ← 纯加法，无 tanh
        H = O * torch.tanh(C)                                # ← tanh 只在输出路上
        outputs.append(H @ W_hq + b_q)
    return torch.cat(outputs, dim=0), (H, C)


# 自检
torch.manual_seed(0)
V, H_d, T, B = 28, 16, 5, 2
params_lstm = get_params_lstm(V, H_d, 'cpu')
X_demo = torch.normal(0, 1, (T, B, V))
state = init_lstm_state(B, H_d, 'cpu')
out, (H_f, C_f) = lstm(X_demo, state, params_lstm)
print(f"输出 {tuple(out.shape)} | H {tuple(H_f.shape)} | C {tuple(C_f.shape)}")
print(f"|C| = {C_f.norm():.4f}  |tanh(C)| 的最大值 = {torch.tanh(C_f).abs().max():.4f}")


# In[2]:


V, H_d = 28, 32
lstm_ref = nn.LSTM(V, H_d, num_layers=1)
print("nn.LSTM 参数:")
for name, p in lstm_ref.named_parameters():
    print(f"  {name:<18}{tuple(p.shape)}  numel={p.numel()}")
print(f"合计 {sum(p.numel() for p in lstm_ref.parameters())}")

x = torch.normal(0, 1, (5, 2, V))            # [T, batch, V]
out, (h_n, c_n) = lstm_ref(x)                # 返回 (output, (h, c))
print(f"\nout {tuple(out.shape)} | h_n {tuple(h_n.shape)} | c_n {tuple(c_n.shape)}")
print(f"out[-1] == h_n[0] ?  {torch.allclose(out[-1], h_n[0], atol=1e-6)}")


# In[4]:


torch.manual_seed(1)
V, H_d, B = 28, 8, 2

print(f"{'b_f偏移':>8}{'F均值':>8}{'|C_0|':>8}{'|C_10|':>9}{'|C_10-C_0|':>13}{'|H_10|':>9}")
print("-" * 62)
for bias in [-10.0, -2.0, 0.0, 2.0, 10.0]:
    p = get_params_lstm(V, H_d, 'cpu')
    with torch.no_grad():
        p[5] += bias                            # 第 6 个参数是 b_f（遗忘门 bias）

    H0 = torch.normal(0, 1, (B, H_d))
    C0 = torch.normal(0, 1, (B, H_d))           # ← 记忆元也非零
    X_seq = torch.normal(0, 1, (10, B, V))      # ← 输入非零

    state = (H0.clone(), C0.clone())
    # 先算第一步 F 的均值
    W_xi, W_hi, b_i, W_xf, W_hf, b_f = p[0], p[1], p[2], p[3], p[4], p[5]
    F0 = torch.sigmoid(X_seq[0] @ W_xf + H0 @ W_hf + b_f)

    for t in range(10):
        _, state = lstm(X_seq[t:t+1], state, p)
    H10, C10 = state

    print(f"{bias:>8.1f}{F0.mean().item():>8.4f}{C0.norm().item():>8.3f}"
          f"{C10.norm().item():>9.3f}{(C10 - C0).norm().item():>13.3f}{H10.norm().item():>9.3f}")

print("\n注：b_f 越大 → F 越接近 1 → C 越倾向于「原样保留」")


# In[5]:


import torch

def grad_path(kind, T, w=0.9, gate=0.99, x=0.3, h0=0.5):
    h = torch.tensor(h0, requires_grad=True)
    hh, c = h, h
    for _ in range(T):
        cand = torch.tanh(w * hh + x)               # 候选内容（都带 tanh）
        if kind == 'rnn':
            hh = cand
        elif kind == 'gru':
            hh = gate * hh + (1 - gate) * cand      # H 本身就是记忆
        else:                                       # lstm
            c = gate * c + (1 - gate) * cand        # C 走纯加法
            hh = torch.tanh(c)                      # H 只是输出版本
    hh.backward()
    return h.grad.item()


print(f"{'T':>4}{'RNN':>13}{'GRU(Z=.99)':>15}{'LSTM(F=.99)':>16}")
print("-" * 50)
for T in [10, 30, 60, 100]:
    print(f"{T:>4}{abs(grad_path('rnn', T)):>13.3e}"
          f"{abs(grad_path('gru', T)):>15.3e}"
          f"{abs(grad_path('lstm', T)):>16.3e}")


# In[ ]:




