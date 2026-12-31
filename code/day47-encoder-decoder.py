#!/usr/bin/env python
# coding: utf-8

# In[7]:


import torch
from torch import nn


class Encoder(nn.Module):
    """编码器基类：forward(X) -> (enc_outputs, state)"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def forward(self, X, *args):
        raise NotImplementedError


class Decoder(nn.Module):
    """解码器基类：init_state 拿编码器信息，forward 逐步解码"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_state(self, enc_outputs, *args):
        raise NotImplementedError

    def forward(self, X, state):
        raise NotImplementedError


# In[8]:


class RNNEncoder(Encoder):
    """最小实现：一层 RNN，输出对所有时间步 + 最后一步状态"""
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens)

    def forward(self, X, *args):
        X = self.embedding(X)          # [T, B, embed]
        output, state = self.rnn(X)    # output [T,B,H], state [1,B,H]
        return output, state


# In[9]:


class RNNDecoder(Decoder):
    """最小实现：纯 seq2seq，只用编码器最后一步 state"""
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size + num_hiddens, num_hiddens)
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, *args):
        # 纯 seq2seq：只取编码器最后一步的状态
        return enc_outputs[1]

    def forward(self, X, state):
        X = self.embedding(X).permute(1, 0, 2)       # [B,T,e] -> [T,B,e]
        context = state[-1].repeat(X.shape[0], 1, 1) # [1,B,H] -> [T,B,H]
        X_and_ctx = torch.cat((X, context), 2)       # [T,B,e+H]
        output, state = self.rnn(X_and_ctx, state)
        return self.dense(output), state             # [T,B,V], state


# In[10]:


class EncoderDecoder(nn.Module):
    """把编码器和解码器拼起来：三行代码"""
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, dec_X, *args):
        enc_outputs, enc_state = self.encoder(enc_X, *args)
        dec_state = self.decoder.init_state(enc_outputs, *args)
        return self.decoder(dec_X, dec_state)


# In[12]:


import torch
from torch import nn


class Encoder(nn.Module):
    """forward(X) -> (enc_out, enc_state)；enc_out:[B,T,H]，enc_state:[L,B,H]"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def forward(self, X, *args):
        raise NotImplementedError


class Decoder(nn.Module):
    """init_state((enc_out, enc_state)) -> dec_state；forward(X, dec_state) -> (pred, state)"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_state(self, enc_outputs, *args):
        raise NotImplementedError

    def forward(self, X, state):
        raise NotImplementedError


class RNNEncoder(Encoder):
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens, batch_first=True)

    def forward(self, X, *args):
        X = self.embedding(X)                        # [B,T] -> [B,T,E]
        enc_out, enc_state = self.rnn(X)             # [B,T,H], [1,B,H]
        return enc_out, enc_state


class RNNDecoder(Decoder):
    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.num_hiddens = num_hiddens
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size + num_hiddens, num_hiddens, batch_first=True)
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, *args):
        # enc_outputs 是元组 (enc_out, enc_state) —— 两个 bug 都是因为这层没对齐
        enc_out, enc_state = enc_outputs             # 解包，名字写清楚
        return enc_state                             # [1,B,H]

    def forward(self, X, state):
        B, T = X.shape                               # 显式取维度，不再猜
        X = self.embedding(X)                        # [B,T,E]
        ctx = state[-1].unsqueeze(1).expand(B, T, self.num_hiddens)  # [B,T,H]
        X_and_ctx = torch.cat((X, ctx), dim=2)       # [B,T,E+H]
        out, state = self.rnn(X_and_ctx, state)      # [B,T,H]
        return self.dense(out), state                # [B,T,V], [1,B,H]


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, dec_X, *args):
        enc_out, enc_state = self.encoder(enc_X, *args)   # 两样都拿
        dec_state = self.decoder.init_state((enc_out, enc_state), *args)  # 元组整个传
        return self.decoder(dec_X, dec_state)


# ---- 形状自检：每一步都断言，第一次跑通后可以删 ----
torch.manual_seed(0)
V, E, H = 20, 8, 16
model = EncoderDecoder(RNNEncoder(V, E, H), RNNDecoder(V, E, H))

src = torch.randint(4, V, (2, 5))     # [B=2, T_src=5]
tgt = torch.randint(4, V, (2, 4))     # [B=2, T_tgt=4]

enc = model.encoder(src)
print("enc_out:", tuple(enc[0].shape), "enc_state:", tuple(enc[1].shape))
st = model.decoder.init_state(enc)
print("dec_state:", tuple(st.shape))
assert st.shape == (1, 2, H), f"dec_state 应该是 [1,B,H]，实际 {tuple(st.shape)}"

out, state = model(src, tgt)
print(f"src {tuple(src.shape)} | tgt {tuple(tgt.shape)} → out {tuple(out.shape)} | state {tuple(state.shape)}")
print(f"参数总量 {sum(p.numel() for p in model.parameters())}")


# In[13]:


torch.manual_seed(0)
B, T_src, T_tgt, H = 2, 5, 4, 16
enc_outputs = torch.randn(T_src, B, H)     # 编码器每个位置的向量
dec_state   = torch.randn(T_tgt, B, H)     # 解码器每个位置的向量

# 让每个解码位置对每个源位置打一个分：形状 [B, T_tgt, T_src]
scores = torch.bmm(dec_state.permute(1, 0, 2),          # [B, T_tgt, H]
                   enc_outputs.permute(1, 2, 0))        # [B, H, T_src]
print("注意力分数形状:", tuple(scores.shape), "= [B, T_tgt, T_src]")

weights = torch.softmax(scores, dim=-1)                 # 每个解码位置在源序列上归一化
print("权重每行求和（应全为 1）:", weights.sum(dim=-1)[0].tolist())

context = torch.bmm(weights, enc_outputs.permute(1, 0, 2))  # [B, T_tgt, H]
print("加权后的上下文:", tuple(context.shape))


# In[ ]:




