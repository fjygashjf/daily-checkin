#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch, random, math
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PAD, BOS, EOS = 0, 1, 2
SYMS = list("abcdef")
V = 4 + len(SYMS)
MAX_LEN, E, H = 8, 16, 32

def pad(seq):
    s = [BOS] + seq + [EOS]
    s = s[:MAX_LEN]
    return s + [PAD] * (MAX_LEN - len(s)), len(s)

def build_data(n, reverse_src=False, seed=0):
    rng = random.Random(seed)
    S, T = [], []
    for _ in range(n):
        L = rng.randint(3, 6)
        s = [rng.randint(4, V - 1) for _ in range(L)]
        t = list(reversed(s))
        if reverse_src:
            s = list(reversed(s))
        S.append(pad(s)); T.append(pad(t))
    X = torch.tensor([x for x, _ in S]); Xv = torch.tensor([v for _, v in S])
    Y = torch.tensor([y for y, _ in T]); Yv = torch.tensor([v for _, v in T])
    return DataLoader(TensorDataset(X, Xv, Y, Yv), batch_size=32, shuffle=True)

def sequence_mask(X, valid_len, value=0):
    mask = torch.arange(X.size(1))[None, :] < valid_len[:, None]
    X = X.clone(); X[~mask] = value
    return X

class MaskLoss(nn.CrossEntropyLoss):
    def forward(self, pred, label, valid_len):
        B = valid_len.shape[0]; T = label.numel() // B
        self.reduction = 'none'
        unweighted = super().forward(pred, label)
        w = sequence_mask(torch.ones(B, T), valid_len).reshape(-1)
        return (w * unweighted).sum() / w.sum()

class Seq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_emb = nn.Embedding(V, E)
        self.enc_rnn = nn.GRU(E, H, batch_first=True)
        self.dec_emb = nn.Embedding(V, E)
        self.dec_rnn = nn.GRU(E + H, H, batch_first=True)
        self.dense = nn.Linear(H, V)

    def encode(self, X):
        out, state = self.enc_rnn(self.enc_emb(X))
        return out, state

    def decode(self, X, state):
        B, T = X.shape
        ctx = state[-1].unsqueeze(1).expand(B, T, H)
        out, state = self.dec_rnn(torch.cat((self.dec_emb(X), ctx), 2), state)
        return self.dense(out), state

    def forward(self, X, dec_in):
        _, state = self.encode(X)
        return self.decode(dec_in, state)[0]

def train(model, dl, epochs=40, lr=0.01):
    loss_fn, opt = MaskLoss(), torch.optim.Adam(model.parameters(), lr)
    for ep in range(1, epochs + 1):
        for Xb, Xv, Yb, Yv in dl:
            loss = loss_fn(model(Xb, Yb[:, :-1]).reshape(-1, V),
                           Yb[:, 1:].reshape(-1), Yv - 1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model

def predict(model, s_ids, max_len=10):
    model.eval()
    with torch.no_grad():
        _, state = model.encode(torch.tensor([s_ids]))
        y, outs = torch.tensor([[BOS]]), []
        for _ in range(max_len):
            pred, state = model.decode(y, state)
            nxt = int(pred[0, -1].argmax())
            if nxt == EOS:
                break
            outs.append(nxt); y = torch.tensor([[nxt]])
    return outs

def bleu(pred, label, k=2):
    if not pred:
        return 0.0
    score = math.exp(min(0, 1 - len(label) / len(pred)))
    for n in range(1, k + 1):
        stock, hit = {}, 0
        for i in range(len(label) - n + 1):
            g = tuple(label[i:i + n]); stock[g] = stock.get(g, 0) + 1
        for i in range(len(pred) - n + 1):
            g = tuple(pred[i:i + n])
            if stock.get(g, 0) > 0:
                hit += 1; stock[g] -= 1
        score *= math.pow(hit / max(len(pred) - n + 1, 1), math.pow(0.5, n))
    return score


# In[2]:


def evaluate(model, reverse_src, n=40, seed=99):
    from collections import defaultdict
    rng = random.Random(seed)
    by_len, allsc = defaultdict(list), []
    for _ in range(n):
        L = rng.randint(3, 6)
        s = [rng.randint(4, V - 1) for _ in range(L)]
        t = list(reversed(s))
        s_in = list(reversed(s)) if reverse_src else s
        s_ids, _ = pad(s_in)
        sc = bleu(predict(model, s_ids), t, k=2)
        by_len[L].append(sc); allsc.append(sc)
    return sum(allsc) / len(allsc), {L: sum(v) / len(v) for L, v in sorted(by_len.items())}

results = {}
for tag, rev in [("正序输入", False), ("反序输入", True)]:
    torch.manual_seed(0)
    m = train(Seq2Seq(), build_data(400, reverse_src=rev, seed=0))
    avg, by_len = evaluate(m, rev)
    results[tag] = (avg, by_len, m)
    print(f"{tag}: 平均 BLEU {avg:.4f} | 分层 {dict((k, round(v,3)) for k,v in by_len.items())}")

print(f"\n完美翻译自检 BLEU = {bleu([4,5,6], [4,5,6], k=2):.4f}（必须是 1.0）")
best = max(results, key=lambda k: results[k][0])
print(f"更好的是：{best}（差 {abs(results['正序输入'][0]-results['反序输入'][0]):.4f}）")


# In[ ]:




