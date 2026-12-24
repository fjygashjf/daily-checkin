#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn

torch.manual_seed(0)
num_inputs, num_hiddens, num_outputs = 4, 8, 4   # 故意用小数，方便看清
T, batch = 5, 2                                  # 5 个时间步，2 个样本

W_xh = torch.normal(0, 0.1, (num_inputs, num_hiddens))
W_hh = torch.normal(0, 0.1, (num_hiddens, num_hiddens))
b_h  = torch.zeros(num_hiddens)
X = torch.normal(0, 1, (T, batch, num_inputs))   # [时间步, batch, 输入维]

H = torch.zeros(batch, num_hiddens)              # 初始隐状态全 0
print(f"X.shape = {tuple(X.shape)} | 初始 H.shape = {tuple(H.shape)}")
print(f"H 初始值全 0: {H.sum().item():.1f}\n")

Hs = []
for t in range(T):
    H = torch.tanh(X[t] @ W_xh + H @ W_hh + b_h)  # ← 核心公式
    Hs.append(H.clone())
    print(f"t={t}  H.norm()={H.norm():.4f}  H[0,:4]={H[0,:4].round(decimals=3).tolist()}")

print(f"\n所有时间步的 H 堆起来: {tuple(torch.stack(Hs).shape)}  ← [T, batch, num_hiddens]")


# In[2]:


rnn = nn.RNN(input_size=4, hidden_size=8, num_layers=1)
print("nn.RNN 的全部参数（注意只有 3 组）:")
for name, p in rnn.named_parameters():
    print(f"  {name:<20} shape={tuple(p.shape)}  numel={p.numel()}")
print(f"合计 {sum(p.numel() for p in rnn.parameters())} 个")

# 同一组参数，跑长度 5 和长度 100 的序列，参数量不变
for T_test in [5, 100, 1000]:
    Xt = torch.normal(0, 1, (T_test, 2, 4))
    out, hn = rnn(Xt)
    print(f"T={T_test:4d} → out.shape={tuple(out.shape)}, hn.shape={tuple(hn.shape)}, "
          f"参数量仍 {sum(p.numel() for p in rnn.parameters())}")


# In[3]:


import torch

def memory_decay(w, T=50):
    """从 h0=1 出发，反复乘 w，返回每个时刻的 |h|"""
    h, hist = torch.tensor(1.0), []
    for _ in range(T):
        h = w * h
        hist.append(abs(h.item()))
    return hist

print(f"{'w':>6}{'h_10':>12}{'h_30':>12}{'h_50':>14}")
for w in [0.5, 0.9, 0.99, 1.0, 1.01, 1.1]:
    hs = memory_decay(w)
    print(f"{w:>6}{hs[9]:>12.6f}{hs[29]:>12.6f}{hs[49]:>14.6f}")

print("\n真实 RNN 的类比：h_t 对 h_1 的依赖 ≈ (W_hh)^(t-1)")
print("谱半径 <1 → 指数衰减（记不住远处）｜>1 → 指数爆炸（梯度飞了）｜=1 → 不增不减（理想但难达到）")


# In[4]:


import torch
from torch import nn

V = 28                                        # 字符级词表大小
loss_fn = nn.CrossEntropyLoss()               # 内部就是 -log(softmax)[target] 再取 mean

def ppl_of(logits, targets):
    loss = loss_fn(logits, targets).item()
    return loss, torch.exp(torch.tensor(loss)).item()

T = 10
targets = torch.randint(0, V, (T,))           # 10 个随机目标字符

# 情形 A：完全瞎猜（logits 全 0 → 均匀分布）
logits_uniform = torch.zeros(T, V)
l, p = ppl_of(logits_uniform, targets)
print(f"A 均匀瞎猜     loss={l:.4f}  perplexity={p:.2f}   ← 应≈V={V}")

# 情形 B：一般般的模型（正确类 logit 稍高）
logits_meh = torch.zeros(T, V)
logits_meh[torch.arange(T), targets] = 2.0
l, p = ppl_of(logits_meh, targets)
print(f"B 略好于瞎猜   loss={l:.4f}  perplexity={p:.2f}")

# 情形 C：很自信且都对（正确类 logit 很高）
logits_good = torch.zeros(T, V)
logits_good[torch.arange(T), targets] = 10.0
l, p = ppl_of(logits_good, targets)
print(f"C 高置信全对   loss={l:.4f}  perplexity={p:.2f}   ← 应接近 1")

# 情形 D：高置信但全错
logits_wrong = torch.zeros(T, V)
wrong = (targets + 1) % V
logits_wrong[torch.arange(T), wrong] = 10.0
l, p = ppl_of(logits_wrong, targets)
print(f"D 高置信全错   loss={l:.4f}  perplexity={p:.2f}   ← 比瞎猜还大")


# In[ ]:




