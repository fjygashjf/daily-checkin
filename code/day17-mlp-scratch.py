#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ================= 第 17 天 · MLP 从零实现（修复版） =================
import torch
from torch import nn                                  # 修复①：补上 nn 导入
from torch.utils import data
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from d2l import torch as d2l

# ---- 1. 数据加载（与第 13 天相同）----
trans = transforms.ToTensor()
mnist_train = FashionMNIST(root="../data", train=True,  transform=trans, download=True)
mnist_test  = FashionMNIST(root="../data", train=False, transform=trans, download=True)
train_iter = data.DataLoader(mnist_train, batch_size=256, shuffle=True,  num_workers=0)
test_iter  = data.DataLoader(mnist_test,  batch_size=256, shuffle=False, num_workers=0)
print("数据就绪:", len(mnist_train), len(mnist_test))

# ---- 2. 参数定义（修复②：一步生成，保持叶子张量身份）----
num_inputs, num_hiddens, num_outputs = 784, 256, 10

W1 = torch.normal(0, 0.01, size=(num_inputs, num_hiddens), requires_grad=True)
b1 = torch.zeros(num_hiddens, requires_grad=True)
W2 = torch.normal(0, 0.01, size=(num_hiddens, num_outputs), requires_grad=True)
b2 = torch.zeros(num_outputs, requires_grad=True)

params = [W1, b1, W2, b2]
print("叶子检查:", [p.is_leaf for p in params])   # 预期 [True, True, True, True]

# ---- 3. 模型：展平 → 线性 → ReLU → 线性 ----
def relu(X):
    return torch.max(X, torch.zeros_like(X))      # max(0, x)

def net(X):
    X = X.reshape((-1, num_inputs))               # (batch,1,28,28) → (batch,784)
    H = relu(X @ W1 + b1)                         # 隐藏层：非线性激活
    return H @ W2 + b2                            # 输出 logits

# ---- 4. 损失：交叉熵（自动均值，吃 logits）----
loss = nn.CrossEntropyLoss()

# ---- 5. 评估函数 ----
def accuracy(y_hat, y):
    return float((y_hat.argmax(axis=1).type(y.dtype) == y).sum())

def evaluate_accuracy(net, data_iter):
    c, t = 0, 0
    with torch.no_grad():
        for X, y in data_iter:
            c += accuracy(net(X), y)
            t += y.numel()
    return c / t

# ---- 6. 训练循环（骨架第 4 次复用）----
lr, num_epochs = 0.1, 5
trainer = torch.optim.SGD(params, lr=lr)

for epoch in range(num_epochs):
    for X, y in train_iter:
        l = loss(net(X), y)          # 前向 + 平均损失（不再 .sum()）
        trainer.zero_grad()          # 清梯度
        l.backward()                 # 反向传播
        trainer.step()               # 更新 4 个参数
    print(f'epoch {epoch+1}: 训练准确率 {evaluate_accuracy(net, train_iter):.3f}, '
          f'测试准确率 {evaluate_accuracy(net, test_iter):.3f}')

# ---- 7. 验收：看学到的模型怎么认图 ----
labels = ['T恤', '裤子', '套头衫', '连衣裙', '外套',
          '凉鞋', '衬衫', '运动鞋', '包', '短靴']
X_demo, y_demo = next(iter(test_iter))
preds = net(X_demo).argmax(axis=1)
for i in range(10):
    mark = '✓' if int(preds[i]) == int(y_demo[i]) else '✗'
    print(f"图{i}: 真实={labels[int(y_demo[i])]:<4} 预测={labels[int(preds[i])]:<4} {mark}")


# In[ ]:




