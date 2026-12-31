#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch, random, math
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SYMS = list("abcdef")                         # 6 个"词"
idx_to_token = ['<pad>', '<bos>', '<eos>', '<unk>'] + SYMS
T2I = {t: i for i, t in enumerate(idx_to_token)}
V = len(idx_to_token)
MAX_LEN = 8                                   # 3~6 个符号 + bos + eos → 最长 8

def make_pair():
    L = random.randint(3, 6)
    seq = [random.randint(4, V - 1) for _ in range(L)]   # 4..9 = a..f
    return seq, list(reversed(seq))

def pad_seq(seq, max_len=MAX_LEN):
    """两端加 bos/eos，再补齐 pad；返回 (序列, 有效长度)"""
    s = [BOS] + seq + [EOS]
    s = s[:max_len]
    valid = len(s)
    return s + [PAD] * (max_len - len(s)), valid

N = 600
data = [make_pair() for _ in range(N)]
src = [pad_seq(s) for s, _ in data]
tgt = [pad_seq(t) for _, t in data]

X = torch.tensor([s for s, _ in src])            # [N, 8]
X_valid = torch.tensor([v for _, v in src])      # [N]
Y = torch.tensor([s for s, _ in tgt])            # [N, 8]
Y_valid = torch.tensor([v for _, v in tgt])      # [N]

ds = TensorDataset(X, X_valid, Y, Y_valid)
dl = DataLoader(ds, batch_size=32, shuffle=True)

print(f"词表 {idx_to_token}")
print(f"样例1: {src[0][0]} (valid={src[0][1]}) → {tgt[0][0]} (valid={tgt[0][1]})")
xb, xvb, yb, yvb = next(iter(dl))
print(f"一个 batch: X {tuple(xb.shape)} X_valid {tuple(xvb.shape)} Y {tuple(yb.shape)} Y_valid {tuple(yvb.shape)}")


# In[2]:


class Encoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def forward(self, X, *args):
        raise NotImplementedError

class Decoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def init_state(self, enc_outputs, *args):
        raise NotImplementedError
    def forward(self, X, state):
        raise NotImplementedError


class Seq2SeqEncoder(Encoder):
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens, batch_first=True)

    def forward(self, X, *args):
        X = self.embedding(X)                     # [B,T] -> [B,T,E]
        enc_out, enc_state = self.rnn(X)          # [B,T,H], [1,B,H]
        return enc_out, enc_state


class Seq2SeqDecoder(Decoder):
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.num_hiddens = num_hiddens
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size + num_hiddens, num_hiddens, batch_first=True)
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, *args):
        enc_out, enc_state = enc_outputs
        return enc_state                          # [1,B,H]

    def forward(self, X, state):
        B, T = X.shape
        X = self.embedding(X)                     # [B,T,E]
        ctx = state[-1].unsqueeze(1).expand(B, T, self.num_hiddens)
        X_and_ctx = torch.cat((X, ctx), dim=2)    # [B,T,E+H]
        out, state = self.rnn(X_and_ctx, state)
        return self.dense(out), state             # [B,T,V], [1,B,H]


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, enc_valid, dec_X, *args):
        enc_out, enc_state = self.encoder(enc_X, enc_valid)
        dec_state = self.decoder.init_state((enc_out, enc_state), enc_valid)
        pred, state = self.decoder(dec_X, dec_state)
        return pred, state


# In[3]:


def sequence_mask(X, valid_len, value=0):
    """把每行 valid_len 之后的位置填成 value"""
    maxlen = X.size(1)
    mask = torch.arange(maxlen, device=X.device)[None, :] < valid_len[:, None]
    X = X.clone()
    X[~mask] = value
    return X


class MaskedSoftmaxCELoss(nn.CrossEntropyLoss):
    """pad 位置权重为 0，分母用有效 token 总数"""
    def forward(self, pred, label, valid_len):
        B = valid_len.shape[0]
        T = label.numel() // B
        self.reduction = 'none'                          # 先不归约，自己加权
        unweighted = super().forward(pred, label)        # [B*T]
        weights = torch.ones(B, T, device=label.device)
        weights = sequence_mask(weights, valid_len).reshape(-1)   # [B*T]
        weighted = weights * unweighted
        return weighted.sum() / weights.sum()


# 自检：制造一个"一半是 pad"的 batch，看 mask 是否生效
loss_fn = MaskedSoftmaxCELoss()
pred = torch.randn(2 * 4, V)                       # [B*T, V]
label = torch.tensor([4, 5, 6, PAD, 4, PAD, PAD, PAD])
valid = torch.tensor([3, 1])
l_masked = loss_fn(pred, label, valid)
l_naive = nn.CrossEntropyLoss()(pred, label)
print(f"mask 后 loss {l_masked.item():.4f} | 不 mask {l_naive.item():.4f}")
print("sequence_mask 演示:\n", sequence_mask(torch.ones(2, 4), valid).int())


# In[4]:


def train_seq2seq(model, data_iter, num_epochs=60, lr=0.01):
    loss_fn = MaskedSoftmaxCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(1, num_epochs + 1):
        total, ntok = 0.0, 0
        for Xb, Xv, Yb, Yv in data_iter:
            dec_in = Yb[:, :-1]        # [B, T-1]  bos w1 ... w_{n-1}
            target = Yb[:, 1:]         # [B, T-1]  w1  w2 ... eos
            pred, _ = model(Xb, Xv, dec_in)              # [B,T-1,V]
            loss = loss_fn(pred.reshape(-1, pred.shape[-1]),
                           target.reshape(-1),
                           Yv - 1)                       # 去掉 bos 那一位
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * (Yv - 1).sum().item()
            ntok += (Yv - 1).sum().item()
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:3d}  平均每 token loss {total/ntok:.4f}")
    return model


torch.manual_seed(0); random.seed(0)
enc = Seq2SeqEncoder(V, 32, 64)
dec = Seq2SeqDecoder(V, 32, 64)
model = EncoderDecoder(enc, dec)
print(f"参数总量 {sum(p.numel() for p in model.parameters())}")
model = train_seq2seq(model, dl)


# In[5]:


def predict_seq2seq(model, src_ids, max_len=12):
    model.eval()
    with torch.no_grad():
        X = torch.tensor([src_ids])                        # [1, T]
        Xv = torch.tensor([len([1 for i in src_ids if i != PAD])])
        enc_out, enc_state = model.encoder(X, Xv)
        dec_state = model.decoder.init_state((enc_out, enc_state), Xv)
        y = torch.tensor([[BOS]])                          # [1,1]
        outs = []
        for _ in range(max_len):
            pred, dec_state = model.decoder(y, dec_state)   # [1,1,V]
            nxt = int(pred[:, -1, :].argmax(dim=-1).item())
            if nxt == EOS:
                break
            outs.append(nxt)
            y = torch.tensor([[nxt]])                       # 下一步喂自己
    return outs


# 抽 5 条看效果：输入 → 期望（倒序） vs 模型输出
random.seed(7)
for _ in range(5):
    s, t = make_pair()
    s_ids, _ = pad_seq(s)
    out_ids = predict_seq2seq(model, s_ids)
    print(f"输入 {[idx_to_token[i] for i in s]}"
          f" → 期望 {[idx_to_token[i] for i in t]}"
          f" | 实际 {[idx_to_token[i] for i in out_ids]}")


# In[6]:


def bleu(pred_tokens, label_tokens, k=2):
    len_pred, len_label = len(pred_tokens), len(label_tokens)
    if len_pred == 0:
        return 0.0
    score = math.exp(min(0, 1 - len_label / len_pred))     # 长度惩罚
    for n in range(1, k + 1):
        num_matches, label_subs = 0, {}
        for i in range(len_label - n + 1):
            gram = tuple(label_tokens[i:i + n])
            label_subs[gram] = label_subs.get(gram, 0) + 1
        for i in range(len_pred - n + 1):
            gram = tuple(pred_tokens[i:i + n])
            if label_subs.get(gram, 0) > 0:
                num_matches += 1
                label_subs[gram] -= 1                      # 每个 gram 只能用一次
        denom = max(len_pred - n + 1, 1)
        score *= math.pow(num_matches / denom, math.pow(0.5, n))
    return score


random.seed(11)
scores = []
for _ in range(30):
    s, t = make_pair()
    s_ids, _ = pad_seq(s)
    out_ids = predict_seq2seq(model, s_ids)
    sc = bleu(out_ids, t, k=2)
    scores.append(sc)
print(f"30 条平均 BLEU: {sum(scores)/len(scores):.4f}")

# 对照：完全正确的翻译，BLEU 应该是多少
s, t = make_pair()
print(f"完美翻译的 BLEU: {bleu(t, t, k=2):.4f}")


# In[ ]:




