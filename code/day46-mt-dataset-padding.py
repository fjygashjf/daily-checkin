#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch, re
from collections import Counter

# ① 极小的英西句对（只为跑通流程，真实数据是 Tatoeba 几万句）
pairs = [
    ("go .", "ve ."),
    ("hi .", "hola ."),
    ("run !", "corre !"),
    ("who ?", "quien ?"),
    ("wow !", "wow !"),
    ("i lost .", "perdi ."),
    ("he is a good man .", "el es un buen hombre ."),
]

def tokenize(lines):
    """小写 + 非字母数字两侧加空格 + 按空格切；中文需另按字符切"""
    out = []
    for line in lines:
        line = re.sub(r'([,.!?])', r' \1 ', line.lower())   # 标点独立成词
        out.append(line.split())
    return out

def build_vocab(token_lists, min_freq=1, reserved=('<unk>', '<pad>', '<bos>', '<eos>')):
    counter = Counter()
    for toks in token_lists:
        counter.update(toks)
    idx_to_token = list(reserved)
    token_to_idx = {t: i for i, t in enumerate(idx_to_token)}
    for tok, f in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if f < min_freq:
            break
        if tok not in token_to_idx:
            idx_to_token.append(tok)
            token_to_idx[tok] = len(idx_to_token) - 1
    return idx_to_token, token_to_idx

src_tokens = tokenize([p[0] for p in pairs])
tgt_tokens = tokenize([p[1] for p in pairs])
src_vocab, src_stoi = build_vocab(src_tokens)
tgt_vocab, tgt_stoi = build_vocab(tgt_tokens)
print("src 词表:", src_vocab)
print("tgt 词表:", tgt_vocab)


# In[2]:


def truncate_pad(line, num_steps, token_to_idx, pad='<pad>'):
    """截断到 num_steps，不足则补 pad；返回 (序列, 有效长度)"""
    line = line[:num_steps]
    valid_len = len(line)
    line = line + [token_to_idx[pad]] * (num_steps - len(line))
    return line, valid_len


num_steps = 8
src_ids, src_lens = [], []
for toks in src_tokens:
    ids, vl = truncate_pad([src_stoi.get(t, 0) for t in toks], num_steps, src_stoi)
    src_lens.append(vl)
    src_ids.append([src_stoi['<bos>']] + ids + [src_stoi['<eos>']])   # 加 bos/eos


# In[3]:


print(f"{'句子':<28}{'ids':<34}{'valid_len'}")
print("-" * 70)
for i, toks in enumerate(src_tokens):
    print(f"{' '.join(toks):<28}{str(src_ids[i]):<34}{src_lens[i]}")


# In[4]:


import torch.nn as nn

loss_fn_mean = nn.CrossEntropyLoss(reduction='mean')
loss_fn_sum  = nn.CrossEntropyLoss(reduction='sum')

# 假设 batch=2、num_steps=4、词表=5；两句真实长度 2 和 4
logits = torch.randn(2, 4, 5)                  # [batch, T, V] 随机预测
targets = torch.tensor([[1, 2, 1, 1],           # 第 1 句：真词 2 个，后 2 个是 pad(1)
                        [3, 4, 2, 0]])          # 第 2 句：4 个全是真词

# a) 不做任何 mask：pad 也参与 loss
loss_a = loss_fn_mean(logits.reshape(-1, 5), targets.reshape(-1))

# b) 用 valid_len 只保留真词
valid_len = torch.tensor([2, 4])
mask = torch.arange(4).expand(2, 4) < valid_len.reshape(-1, 1)   # [2,4] 布尔
print("mask:\n", mask)
loss_b = loss_fn_mean(logits.reshape(-1, 5)[mask.reshape(-1)],
                      targets.reshape(-1)[mask.reshape(-1)])

print(f"\n不 mask 的 loss: {loss_a.item():.4f}")
print(f"mask 后的 loss : {loss_b.item():.4f}")
print(f"差异            : {abs(loss_a.item() - loss_b.item()):.4f}")


# In[5]:


def length_to_mask(valid_len, num_steps):
    """valid_len: [B] → mask: [B, num_steps]，前 valid_len 个为 True"""
    return torch.arange(num_steps).expand(len(valid_len), num_steps) < valid_len.reshape(-1, 1)

vl = torch.tensor([3, 5, 1])
m = length_to_mask(vl, 6)
print(m.int())                       # 用 int 打印更直观：1=有效，0=pad
print("每行有效个数:", m.sum(dim=1).tolist())


# In[ ]:




