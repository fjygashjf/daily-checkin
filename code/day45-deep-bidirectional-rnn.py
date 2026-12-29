#!/usr/bin/env python
# coding: utf-8

# In[2]:


import torch
from torch import nn

torch.manual_seed(0)
V, H, T, B = 28, 16, 5, 3        # 词表 28、隐藏 16、5 步、3 个样本

def layer_params(in_dim, H, device='cpu'):
    """一层的三个参数：输入矩阵、循环矩阵、偏置"""
    W_xh = torch.normal(0, 0.1, size=(in_dim, H), device=device)
    W_hh = torch.normal(0, 0.1, size=(H, H), device=device)
    b_h  = torch.zeros(H, device=device)
    for p in (W_xh, W_hh, b_h):
        p.requires_grad_(True)
    return W_xh, W_hh, b_h

p1 = layer_params(V, H)           # 第 1 层：输入 V 维（one-hot）
p2 = layer_params(H, H)           # 第 2 层：输入 H 维（第 1 层的输出）
W_hq = torch.normal(0, 0.1, size=(H, V)); W_hq.requires_grad_(True)
b_q  = torch.zeros(V, requires_grad=True)

print(f"第1层 W_xh {tuple(p1[0].shape)} | 第2层 W_xh {tuple(p2[0].shape)}")
print(f"注意：第2层的输入维度是 {p2[0].shape[0]} = H，而不是 V")


# In[3]:


def rnn_2layer(inputs, h1, h2):
    """inputs: [T, B, V]；返回 (每步最后层输出列表, 最终 h1, 最终 h2)"""
    outs = []
    for X in inputs:                                    # X: [B, V]
        h1 = torch.tanh(X @ p1[0] + h1 @ p1[1] + p1[2]) # 第 1 层
        h2 = torch.tanh(h1 @ p2[0] + h2 @ p2[1] + p2[2])# 第 2 层，吃 h1
        outs.append(h2)
    return outs, h1, h2


# In[4]:


h1 = torch.zeros(B, H)
h2 = torch.zeros(B, H)
X_seq = torch.zeros(T, B, V); X_seq[:, :, 5] = 1.0   # one-hot 的索引 5
outs, h1, h2 = rnn_2layer(X_seq, h1, h2)

print(f"每步输出 1 个 {tuple(outs[0].shape)}，共 {len(outs)} 步")
print(f"最终 h1 {tuple(h1.shape)} | 最终 h2 {tuple(h2.shape)}")
print(f"第 1 层参数 {sum(p.numel() for p in p1)} | 第 2 层参数 {sum(p.numel() for p in p2)}")


# In[5]:


rnn1 = nn.RNN(input_size=V, hidden_size=H, num_layers=1)
rnn2 = nn.RNN(input_size=V, hidden_size=H, num_layers=2)

print("num_layers=1:")
for name, p in rnn1.named_parameters():
    print(f"  {name:<18}{tuple(p.shape)}")
print("num_layers=2:")
for name, p in rnn2.named_parameters():
    print(f"  {name:<18}{tuple(p.shape)}")

print(f"\n1 层参数 {sum(p.numel() for p in rnn1.parameters())}")
print(f"2 层参数 {sum(p.numel() for p in rnn2.parameters())}")


# In[6]:


pf = layer_params(V, H)          # 正向
pb = layer_params(V, H)          # 反向（参数独立！）

def rnn_bidirectional(inputs, h_f, h_b):
    """inputs: [T, B, V]；返回 [T, B, 2H] 的拼接输出"""
    # ① 正向：从左到右
    outs_f = []
    for t in range(inputs.shape[0]):
        h_f = torch.tanh(inputs[t] @ pf[0] + h_f @ pf[1] + pf[2])
        outs_f.append(h_f)

    # ② 反向：从右到左（把时间轴倒过来跑）
    outs_b_rev = []
    for t in reversed(range(inputs.shape[0])):
        h_b = torch.tanh(inputs[t] @ pb[0] + h_b @ pb[1] + pb[2])
        outs_b_rev.append(h_b)

    outs_b = outs_b_rev[::-1]                 # ← 翻回来，对齐时间
    # ③ 拼接：最后维 [H] → [2H]
    outs = [torch.cat([outs_f[t], outs_b[t]], dim=1) for t in range(len(outs_f))]
    return outs, h_f, h_b

h_f = torch.zeros(B, H); h_b = torch.zeros(B, H)
outs_bi, h_f, h_b = rnn_bidirectional(X_seq, h_f, h_b)
print(f"双向输出每步 {tuple(outs_bi[0].shape)}  ← 最后维应为 2H = {2*H}")
print(f"前向最终状态 {tuple(h_f.shape)} | 反向最终状态 {tuple(h_b.shape)}")


# In[7]:


rnn_bi = nn.RNN(input_size=V, hidden_size=H, num_layers=1, bidirectional=True)
x = torch.zeros(T, B, V); x[:, :, 5] = 1.0
out, h_n = rnn_bi(x)
print(f"nn.RNN(bidirectional=True) → out {tuple(out.shape)} | h_n {tuple(h_n.shape)}")
print(f"参数量 {sum(p.numel() for p in rnn_bi.parameters())}（应为单向的 2 倍）")


# In[8]:


torch.manual_seed(3)
X_a = torch.zeros(T, B, V); X_a[:, :, 5] = 1.0      # 全程都是"索引5"
X_b = X_a.clone(); X_b[T-1, :, 5] = 0.0; X_b[T-1, :, 7] = 1.0   # 只改最后一步

outs_a, _, _ = rnn_bidirectional(X_a, torch.zeros(B,H), torch.zeros(B,H))
outs_b, _, _ = rnn_bidirectional(X_b, torch.zeros(B,H), torch.zeros(B,H))

for t in [0, 1, T-1]:
    f_diff = (outs_a[t][:, :H] - outs_b[t][:, :H]).abs().max().item()
    b_diff = (outs_a[t][:, H:] - outs_b[t][:, H:]).abs().max().item()
    print(f"t={t}: 前向部分差异 {f_diff:.4e} | 反向部分差异 {b_diff:.4e}")


# In[12]:


import math, random, re
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

SAMPLE = ("The Time Traveller was expounding a recondite matter to us. "
          "His grey eyes shone and twinkled, and his usually pale face was flushed. "
          "The fire burned brightly and the soft radiance filled the room.")
text = SAMPLE * 30                                  # 兜底语料（够跑通，别在意数值）
tokens = list(re.sub('[^A-Za-z]+', ' ', text.lower()))

class Vocab:
    def __init__(self, tokens, min_freq=2, reserved=('<unk>',)):
        freq = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        self.token_freqs = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
        self.idx_to_token = list(reserved)
        self.token_to_idx = {t: i for i, t in enumerate(self.idx_to_token)}
        for t, f in self.token_freqs:
            if f < min_freq:
                break
            if t not in self.token_to_idx:
                self.idx_to_token.append(t)
                self.token_to_idx[t] = len(self.idx_to_token) - 1
    def __len__(self): return len(self.idx_to_token)
    @property
    def unk(self): return 0
    def __getitem__(self, tks):
        if not isinstance(tks, (list, tuple)):
            return self.token_to_idx.get(tks, self.unk)
        return [self.__getitem__(t) for t in tks]
    def to_tokens(self, idx):
        if not isinstance(idx, (list, tuple)):
            return self.idx_to_token[idx]
        return [self.idx_to_token[i] for i in idx]

vocab = Vocab(tokens, min_freq=2)
corpus = vocab[tokens]
VS = len(vocab)

def make_batches(corpus, batch_size=16, num_steps=16):
    corpus = corpus[random.randint(0, num_steps - 1):]
    n_sub = (len(corpus) - 1) // num_steps
    starts = list(range(0, n_sub * num_steps, num_steps))
    random.shuffle(starts)
    def seg(p): return corpus[p:p + num_steps]
    n_batch = n_sub // batch_size
    for i in range(0, batch_size * n_batch, batch_size):
        pos = starts[i:i + batch_size]
        yield (torch.tensor([seg(j) for j in pos]),
               torch.tensor([seg(j + 1) for j in pos]))


# In[10]:


class RNNLM(nn.Module):
    def __init__(self, vocab_size, hidden, num_layers=1, bidirectional=False):
        super().__init__()
        self.rnn = nn.RNN(vocab_size, hidden, num_layers=num_layers,
                          bidirectional=bidirectional)
        d = 2 if bidirectional else 1
        self.linear = nn.Linear(hidden * d, vocab_size)
        self.V = vocab_size

    def forward(self, x_long):
        X = F.one_hot(x_long.T.long(), self.V).float()   # [T,B,V]
        Y, _ = self.rnn(X)                                # [T,B,H*d]
        return self.linear(Y.reshape(-1, Y.shape[-1]))    # [T*B, V]


# In[11]:


def train_and_eval(model, epochs=8, lr=0.5):
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        total, n = 0.0, 0
        for X, Y in make_batches(corpus, 16, 16):
            out = model(X)
            loss = loss_fn(out, Y.T.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * Y.numel(); n += Y.numel()
        hist.append(math.exp(total / n))
    return hist

torch.manual_seed(0); random.seed(0)
models = {
    "1层单向": RNNLM(VS, 32, num_layers=1, bidirectional=False),
    "2层单向": RNNLM(VS, 32, num_layers=2, bidirectional=False),
    "1层双向": RNNLM(VS, 32, num_layers=1, bidirectional=True),
}
print(f"{'模型':<10}{'参数':>8}{'首轮ppl':>10}{'末轮ppl':>10}")
print("-" * 40)
for name, m in models.items():
    h = train_and_eval(m)
    print(f"{name:<10}{sum(p.numel() for p in m.parameters()):>8}{h[0]:>10.2f}{h[-1]:>10.2f}")


# In[ ]:




