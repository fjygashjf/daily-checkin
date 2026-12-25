#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, re, math, random, urllib.request
import torch
from torch import nn

SAMPLE = """The Time Traveller (for so it will be convenient to speak of him)
was expounding a recondite matter to us. His grey eyes shone and twinkled,
and his usually pale face was flushed and animated. The fire burned brightly,
and the soft radiance of the incandescent lights in the lilies of silver
caught by the bulbs was a pretty sight. It was, indeed, a pretty sight."""

text = None
for url in ["https://zh.d2l.ai/data/timemachine.txt",
            "https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt"]:
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            text = r.read().decode("utf-8", errors="ignore")
        print("✅ 语料下载成功:", url)
        break
    except Exception as e:
        print("❌ 失败:", type(e).__name__)

if text is None:
    text = SAMPLE * 40
    print(f"⚠️ 使用兜底文本，长度 {len(text)}（词表小、统计不准，仅跑通流程）")


class Vocab:
    def __init__(self, tokens, min_freq=0, reserved=('<unk>',)):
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

    def __len__(self):
        return len(self.idx_to_token)

    @property
    def unk(self):
        return 0

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(t) for t in tokens]

    def to_tokens(self, indices):
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[i] for i in indices]


tokens = list(re.sub('[^A-Za-z]+', ' ', text.lower()))
vocab = Vocab(tokens, min_freq=2)
corpus = vocab[tokens]

print(f"词元数 {len(tokens)} | 词表大小 {len(vocab)} | corpus 长度 {len(corpus)}")
print(f"corpus 前 20: {corpus[:20]}  → 还原: {vocab.to_tokens(corpus[:20])!r}")


# In[3]:


def seq_data_iter_random(corpus, batch_size, num_steps):
    corpus = corpus[random.randint(0, num_steps - 1):]
    num_subseqs = (len(corpus) - 1) // num_steps
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))
    random.shuffle(initial_indices)
    def data(pos):
        return corpus[pos: pos + num_steps]
    num_batches = num_subseqs // batch_size
    for i in range(0, batch_size * num_batches, batch_size):
        pos = initial_indices[i: i + batch_size]
        yield torch.tensor([data(j) for j in pos]), torch.tensor([data(j + 1) for j in pos])


batch_size, num_steps = 32, 32
random.seed(0)
train_iter = list(seq_data_iter_random(corpus, batch_size, num_steps))
print(f"batch 数: {len(train_iter)}")

X0, Y0 = train_iter[0]
print(f"X.shape={tuple(X0.shape)}  Y.shape={tuple(Y0.shape)}  dtype={X0.dtype}")
print(f"X[0] 文字片段: {''.join(vocab.to_tokens(X0[0].tolist()))!r}")
print(f"Y[0] 文字片段: {''.join(vocab.to_tokens(Y0[0].tolist()))!r}  ← 与 X 错一位")


# In[4]:


def one_hot(x, num_classes):
    return nn.functional.one_hot(x.T, num_classes).to(torch.float32)

X_demo = X0[:2, :3]                        # 取前 2 个样本、前 3 个时间步
print(f"原始 X_demo.shape = {tuple(X_demo.shape)}  （batch, 时间步）")
Xoh = one_hot(X_demo, len(vocab))
print(f"one-hot 后 shape = {tuple(Xoh.shape)}   （时间步, batch, 词表）")
print(f"X_demo[0] = {X_demo[0].tolist()} → 对应 one-hot 的 argmax: {Xoh[:, 0, :].argmax(dim=1).tolist()}")


# In[5]:


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("使用设备:", device)

def get_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        return torch.normal(0, 0.01, size=shape, device=device)   # 叶子张量，可直接开梯度
    W_xh = normal((num_inputs, num_hiddens))
    W_hh = normal((num_hiddens, num_hiddens))
    b_h  = torch.zeros(num_hiddens, device=device)
    W_hq = normal((num_hiddens, num_outputs))
    b_q  = torch.zeros(num_outputs, device=device)
    params = [W_xh, W_hh, b_h, W_hq, b_q]
    for p in params:
        p.requires_grad_(True)
    return params


def init_rnn_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device),)


def rnn(inputs, state, params):
    W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs = []
    for X in inputs:                                     # 逐时间步
        H = torch.tanh(X @ W_xh + H @ W_hh + b_h)
        outputs.append(H @ W_hq + b_q)
    return torch.cat(outputs, dim=0), (H,)


num_hiddens = 32
params = get_params(len(vocab), num_hiddens, device)
print("参数量:", [tuple(p.shape) for p in params])
print("总参数:", sum(p.numel() for p in params))

# 自检：跑一个 batch，看形状
state = init_rnn_state(X0.shape[0], num_hiddens, device)
inputs = one_hot(X0, len(vocab)).to(device)
y_hat, state = rnn(inputs, state, params)
print(f"\ninputs {tuple(inputs.shape)} → y_hat {tuple(y_hat.shape)} | state {tuple(state[0].shape)}")
print(f"y_hat 应该 = [T*batch, V] = [{num_steps * batch_size}, {len(vocab)}]")


# In[6]:


def grad_clipping(params, theta):
    """把全体参数梯度的总范数压到不超过 theta（等比缩放，不改方向）"""
    params = [p for p in params if p.requires_grad and p.grad is not None]
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))
    if norm > theta:
        for p in params:
            p.grad[:] *= theta / norm
    return norm.item()

# 先算一个 batch 的梯度，看原始范数有多大
loss_fn = nn.CrossEntropyLoss()
y = Y0.T.reshape(-1).to(device)
l = loss_fn(y_hat, y)                 # y_hat 是 Cell 4 算的
print(f"一个 batch 的 loss = {l.item():.4f}（瞎猜 ≈ ln28 = {math.log(len(vocab)):.4f}）")
l.backward()

norm_before = torch.sqrt(sum((p.grad ** 2).sum() for p in params)).item()
grad_clipping(params, theta=1.0)
norm_after = torch.sqrt(sum((p.grad ** 2).sum() for p in params)).item()
print(f"梯度总范数：裁剪前 {norm_before:.4f} → 裁剪后 {norm_after:.4f}")


# In[8]:


opt_test = torch.optim.SGD(params, lr=0.5)
for step in range(3):
    state = init_rnn_state(X0.shape[0], num_hiddens, device)
    y_hat_t, _ = rnn(one_hot(X0, len(vocab)).to(device), state, params)
    l_t = loss_fn(y_hat_t, Y0.T.reshape(-1).to(device))
    opt_test.zero_grad(); l_t.backward()
    grad_clipping(params, 1.0); opt_test.step()
    print(f"step {step}: loss={l_t.item():.4f}")


# In[9]:


def detach(state):
    return tuple(s.detach() for s in state)


def train_rnn_scratch(params, vocab, train_iter, num_hiddens, device,
                      lr=0.5, num_epochs=30, theta=1.0):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(params, lr)
    V = len(vocab)
    history = []
    for epoch in range(num_epochs):
        total_loss, n_tok = 0.0, 0
        for X, Y in train_iter:
            # ① 每个 batch 重置状态（随机采样的 batch 在时间上互不相邻）
            state = init_rnn_state(X.shape[0], num_hiddens, device)
            inputs = one_hot(X, V).to(device)
            y = Y.T.reshape(-1).to(device)

            y_hat, state = rnn(inputs, state, params)
            l = loss_fn(y_hat, y)
            optimizer.zero_grad()
            l.backward()
            grad_clipping(params, theta)
            optimizer.step()

            total_loss += l.item() * y.numel()
            n_tok += y.numel()

        ppl = math.exp(total_loss / n_tok)
        history.append(ppl)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1:2d}  平均 loss {total_loss/n_tok:.4f}  困惑度 {ppl:8.2f}")
    return history


history = train_rnn_scratch(params, vocab, train_iter, num_hiddens, device,
                            lr=0.5, num_epochs=30, theta=1.0)


# In[13]:


def predict_ch8(prefix, num_preds, vocab, params, num_hiddens, device):
    state = init_rnn_state(1, num_hiddens, device)
    outputs = [vocab[prefix[0]]]
    get_input = lambda: torch.tensor([outputs[-1]], device=device).reshape((1, 1))

    for y in prefix[1:]:                                # 预热：喂真实前缀
        _, state = rnn(one_hot(get_input(), len(vocab)), state, params)
        outputs.append(vocab[y])

    for _ in range(num_preds):
        y, state = rnn(one_hot(get_input(), len(vocab)), state, params)
        # y.shape = [batch, V]（因为只喂了 1 个时间步），argmax 取最后一维
        outputs.append(int(y.argmax(dim=-1)[0]))

    return ''.join(vocab.to_tokens(outputs))


print("—— 生成结果 ——")
for prefix in ['the time ', 'in the ', 'a ']:
    print(f"前缀 {prefix!r} →")
    print(predict_ch8(prefix, 200, vocab, params, num_hiddens, device))
    print()


# In[12]:


class RNNModel(nn.Module):
    def __init__(self, rnn_layer, vocab_size):
        super().__init__()
        self.rnn = rnn_layer
        self.vocab_size = vocab_size
        self.num_hiddens = rnn_layer.hidden_size
        self.linear = nn.Linear(self.num_hiddens, vocab_size)

    def forward(self, inputs, state):
        # inputs: [batch, T] 的 long；先转置再 one-hot
        X = nn.functional.one_hot(inputs.T.long(), self.vocab_size).to(torch.float32)
        Y, state = self.rnn(X, state)                # Y: [T, batch, H]
        output = self.linear(Y.reshape((-1, Y.shape[-1])))   # [T*batch, V]
        return output, state

    def begin_state(self, batch_size, device):
        return torch.zeros((1, batch_size, self.num_hiddens), device=device)


net = RNNModel(nn.RNN(input_size=len(vocab), hidden_size=32, num_layers=1), len(vocab)).to(device)
print("简洁实现各层参数:")
for name, p in net.named_parameters():
    print(f"  {name:<16} {tuple(p.shape)}  numel={p.numel()}")
print(f"简洁实现总参数: {sum(p.numel() for p in net.parameters())}")
print(f"手写实现总参数: {sum(p.numel() for p in params)}")

# 形状自检
state = net.begin_state(X0.shape[0], device)
out, state = net(X0.to(device), state)
print(f"\n输入 {tuple(X0.shape)} → 输出 {tuple(out.shape)}，应与手写版一致 [{num_steps*batch_size}, {len(vocab)}]")
print(f"state: {tuple(state.shape)}")


# In[ ]:




