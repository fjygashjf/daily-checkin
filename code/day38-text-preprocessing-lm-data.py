#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, urllib.request

SAMPLE = """The Time Traveller (for so it will be convenient to speak of him)
was expounding a recondite matter to us. His grey eyes shone and twinkled,
and his usually pale face was flushed and animated. The fire burned brightly,
and the soft radiance of the incandescent lights in the lilies of silver
caught by the bulbs was a pretty sight. It was, indeed, a pretty sight."""

URLS = [
    "https://zh.d2l.ai/data/timemachine.txt",
    "https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt",
]

text = None
for url in URLS:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            text = r.read().decode("utf-8", errors="ignore")
        print(f"✅ 已下载: {url}")
        break
    except Exception as e:
        print(f"❌ 失败: {url.split('/')[-1]} -> {type(e).__name__}")

if text is None:
    text = SAMPLE * 40          # 兜底：重复到约 2000 字符，只为跑通流程
    print("⚠️ 使用内置兜底文本（词表很小，统计结果仅供跑通）")

print(f"语料长度: {len(text)} 字符")
print("前 120 字符:\n", text[:120].replace("\n", "⏎"))


# In[2]:


import re

def tokenize_char(text):
    """按字符切：全部转小写，只保留字母"""
    return list(re.sub('[^A-Za-z]+', ' ', text.lower()))

def tokenize_word(text):
    """按词切：转小写后按空白切分"""
    return re.sub('[^A-Za-z]+', ' ', text.lower()).split()

tokens_char = tokenize_char(text)
tokens_word = tokenize_word(text)

print(f"按字符切: {len(tokens_char)} 个词元，前 40 个: {tokens_char[:40]}")
print(f"按词切  : {len(tokens_word)} 个词元，前 15 个: {tokens_word[:15]}")
print(f"字符种类: {len(set(tokens_char))} 种 | 词种类: {len(set(tokens_word))} 种")


# In[3]:


class Vocab:
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []
        # 1) 统计词频（Counter 就是带默认值的字典）
        counter = {}
        for tok in tokens:
            counter[tok] = counter.get(tok, 0) + 1
        # 2) 按频次降序、同频按字典序排（保证可复现）
        self._token_freqs = sorted(counter.items(),
                                   key=lambda x: (-x[1], x[0]))
        # 3) 索引 0 永远留给 <unk>，保留词依次排
        self.idx_to_token = ['<unk>'] + reserved_tokens
        self.token_to_idx = {tok: i for i, tok in enumerate(self.idx_to_token)}
        # 4) 只有频次 >= min_freq 的词进词表
        for tok, freq in self._token_freqs:
            if freq < min_freq:
                break                      # 已按频次降序，后面都更小
            if tok not in self.token_to_idx:
                self.idx_to_token.append(tok)
                self.token_to_idx[tok] = len(self.idx_to_token) - 1

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(tok) for tok in tokens]

    @property
    def unk(self):
        return 0

    def to_tokens(self, indices):
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[i] for i in indices]


vocab = Vocab(tokens_char, min_freq=2)
print(f"词表大小: {len(vocab)}")
print(f"索引 0-10: {vocab.idx_to_token[:11]}")
print(f"高频词前 10: {[t for t, f in vocab._token_freqs[:10]]}")
print(f"测试 ^o^ → {vocab['^']}  不存在的词 → {vocab['Q']}（应等于 unk=0）")


# In[6]:


corpus = vocab[tokens_char]          # 全文每个字符都换成索引
print(f"corpus 长度 {len(corpus)}，前 30 个索引: {corpus[:30]}")
print(f"原文前 30 字符: {''.join(tokens_char[:30])!r}")
print(f"词表大小 {len(vocab)}（27 种字母/空格 + <unk>）")

import matplotlib.pyplot as plt
top_n = min(30, len(vocab._token_freqs))        # ← 关键修正：取不到 30 就用实际种类数
freqs = [f for _, f in vocab._token_freqs[:top_n]]
labels = [t for t, _ in vocab._token_freqs[:top_n]]

plt.figure(figsize=(12, 3.5))
plt.bar(range(top_n), freqs)
plt.xticks(range(top_n), [l if l.strip() else '␣' for l in labels], rotation=45)  # 空格显示成 ␣
plt.yscale('log')
plt.title(f'Top {top_n} 词频（Zipf 定律：频次 ∝ 1/rank^α）')
plt.tight_layout(); plt.show()

for rank, (tok, f) in enumerate(zip(labels, freqs), start=1):
    print(f"  第 {rank:2d} 名 {tok!r:>4} 出现 {f:6d} 次")


# In[7]:


from collections import Counter

uni = Counter(corpus[1:])                                  # 一元：每个词元出现次数
bi  = Counter(zip(corpus[:-1], corpus[1:]))                 # 二元：(前一个, 后一个) 成对次数

total_bi = sum(bi.values())
print(f"二元组合种类: {len(bi)} | 总次数: {total_bi}")

# P(next | prev) 的 top5：给定前一个词，最可能出现的词
for prev in [vocab['e'], vocab[' ']]:
    print(f"\n前一个词元 = {vocab.to_tokens(prev)!r} 时，最可能的后续 top5：")
    cand = [(nxt, c) for (p, nxt), c in bi.items() if p == prev]
    for nxt, c in sorted(cand, key=lambda x: -x[1])[:5]:
        print(f"   {vocab.to_tokens(nxt)!r:>6}  次数 {c:4d}  频率 {c / sum(x[1] for x in cand):.3f}")

# 用二元语法做马尔可夫链生成（对比下一个 Cell 的随机采样）
import random
random.seed(0)
next_map = {}
for (p, n), c in bi.items():
    next_map.setdefault(p, []).append((n, c))

def gen_by_bigram(vocab, start, n=40):
    outs = [start]
    for _ in range(n):
        cand = next_map.get(outs[-1])
        if not cand:
            break
        toks, weights = zip(*cand)
        outs.append(random.choices(toks, weights=weights)[0])
    return ''.join(vocab.to_tokens(outs))

print("\n二元语法生成 60 个字符:")
print(gen_by_bigram(vocab, vocab[' '], 60))


# In[8]:


import torch, random

def seq_data_iter_random(corpus, batch_size, num_steps):
    # 随机丢弃开头若干词元，让每个 epoch 的切分位置不同
    corpus = corpus[random.randint(0, num_steps - 1):]
    # 能切出多少个完整片段
    num_subseqs = (len(corpus) - 1) // num_steps
    # 每个片段的起始索引
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))
    random.shuffle(initial_indices)

    def data(pos):
        return corpus[pos: pos + num_steps]

    num_batches = num_subseqs // batch_size
    for i in range(0, batch_size * num_batches, batch_size):
        pos = initial_indices[i: i + batch_size]
        X = [data(j) for j in pos]
        Y = [data(j + 1) for j in pos]          # Y = X 右移一位
        yield torch.tensor(X), torch.tensor(Y)


torch.manual_seed(0); random.seed(0)
my_iter = seq_data_iter_random(corpus, batch_size=2, num_steps=5)
for bi_idx, (X, Y) in enumerate(my_iter):
    print(f"\nbatch {bi_idx}  X.shape={tuple(X.shape)}  Y.shape={tuple(Y.shape)}")
    print(f"  X = {X.tolist()}")
    print(f"  Y = {Y.tolist()}")
    print(f"  X 转文字: {[vocab.to_tokens(x) for x in X.tolist()]}")
    if bi_idx >= 2:
        print("  ... 只显示前 3 个 batch")
        break


# In[9]:


def seq_data_iter_sequential(corpus, batch_size, num_steps):
    offset = random.randint(0, num_steps)
    num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size
    Xs = torch.tensor(corpus[offset: offset + num_tokens]).reshape(batch_size, -1)
    Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens]).reshape(batch_size, -1)
    num_batches = Xs.shape[1] // num_steps
    for i in range(0, num_steps * num_batches, num_steps):
        X = Xs[:, i: i + num_steps]
        Y = Ys[:, i: i + num_steps]
        yield X, Y


torch.manual_seed(0); random.seed(0)
seq_iter = seq_data_iter_sequential(corpus, batch_size=2, num_steps=5)
for bi_idx, (X, Y) in enumerate(seq_iter):
    print(f"\nbatch {bi_idx}  X.shape={tuple(X.shape)}")
    print(f"  X[0] 转文字: {vocab.to_tokens(X[0].tolist())}")
    print(f"  Y[0] 转文字: {vocab.to_tokens(Y[0].tolist())}")
    print(f"  X[1] 转文字: {vocab.to_tokens(X[1].tolist())}")
    if bi_idx >= 2:
        print("  ... 只显示前 3 个 batch")
        break


# In[10]:


random.seed(0); torch.manual_seed(0)
r_iter = seq_data_iter_random(corpus, batch_size=4, num_steps=5)
s_iter = seq_data_iter_sequential(corpus, batch_size=4, num_steps=5)

r_batches = list(r_iter)
s_batches = list(s_iter)
print(f"随机采样: {len(r_batches)} 个 batch，每个 {r_batches[0][0].shape}")
print(f"顺序分区: {len(s_batches)} 个 batch，每个 {s_batches[0][0].shape}")

used_r = len(r_batches) * 4 * 5
used_s = len(s_batches) * 4 * 5
print(f"随机采样用到 {used_r} / {len(corpus)} 个词元（{(used_r)/len(corpus):.1%}）")
print(f"顺序分区用到 {used_s} / {len(corpus)} 个词元（{(used_s)/len(corpus):.1%}）")

# 验证：顺序分区里，第 0 个 batch 的 X[0] 紧接第 1 个 batch 的 X[0]
print(f"\n顺序: batch0.X[0] = {vocab.to_tokens(s_batches[0][0][0].tolist())}")
print(f"顺序: batch1.X[0] = {vocab.to_tokens(s_batches[1][0][0].tolist())}  ← 应紧接上一行")


# In[ ]:




