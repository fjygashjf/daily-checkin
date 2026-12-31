# 第47天 · 9.6 编码器-解码器架构

## 今日完成
- 读完 9.6：Encoder / Decoder / EncoderDecoder 三层抽象，state 如何从编码器传到解码器
- 实现最小 RNNEncoder + RNNDecoder（GRU + embedding），验证形状 [T,B,V]
- teacher forcing 错位构造：dec_input = tgt[:-1]，dec_target = tgt[1:]
- 预告注意力：用 bmm 算 [B, T_tgt, T_src] 分数，softmax 后求和为 1

## 学到的东西
- 编码器返回两样：enc_outputs（每步输出，供注意力）和 state（最终状态，供解码初始值）
- 纯 seq2seq 只用 state → 整句压进定长向量，这是它的根本瓶颈，也是注意力的动机
- Decoder.init_state 单独成一个方法，是为了让子类决定"用 enc_outputs 的哪部分"
- teacher forcing：训练喂真实词，推理喂自己的输出 → exposure bias（第37天多步预测同一问题）
- dec_input 必须以 <bos> 打头，否则第一步就得"看到答案 y1"（泄漏）
- nn.Embedding 等价于 one-hot @ 权重矩阵，但只查表不算乘法
- GRU 的第二个参数是初始状态：[T,B,embed+H] + state → 从编码器状态继续
- bmm 要求 batch 在第 0 维；weights.sum(dim=-1) 应全为 1

## 我的思考
- 定长 state 会丢多少信息？句子长度从 10 加到 50，翻译质量会怎么变？
- 如果我让解码器每步都把 enc_outputs 拼进输入（不加权，全拼），和注意力差在哪？
- 为什么现在的机器翻译全用 Transformer 而不是 LSTM 编码器-解码器？（提示：并行 + 长依赖）

## 明日计划
- 9.7 序列到序列学习（seq2seq）：完整的训练循环、BLEU 评估、teacher forcing 的实现细节
