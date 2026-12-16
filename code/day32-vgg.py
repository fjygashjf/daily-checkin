#!/usr/bin/env python
# coding: utf-8

# In[1]:


import time
import torch
from torch import nn
import torchvision
from torchvision import transforms

def vgg_block(num_convs, in_channels, out_channels):
    """一个 VGG 块：num_convs 个 3x3 卷积 + 1 个 2x2 最大池化"""
    layers = []
    for _ in range(num_convs):
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
        in_channels = out_channels        # ★ 后续卷积的输入通道变成当前的输出通道
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)         # ★ 星号解包成参数


# In[2]:


X = torch.rand(size=(1, 1, 28, 28))
blk = vgg_block(2, 1, 64)
print(blk)
print("输出形状:", blk(X).shape)      # 期望 [1, 64, 14, 14]


# In[3]:


def vgg(conv_arch):
    conv_blks = []
    in_channels = 1                                 # 灰度图，1 个输入通道
    for (num_convs, out_channels) in conv_arch:
        conv_blks.append(vgg_block(num_convs, in_channels, out_channels))
        in_channels = out_channels

    return nn.Sequential(
        *conv_blks,                                  # ★ 所有块铺开
        nn.Flatten(),
        nn.Linear(out_channels * 3 * 3, 512), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(256, 10)
    )

# 3 个块：28 → 14 → 7 → 3
conv_arch = ((1, 64), (1, 128), (2, 256))
net = vgg(conv_arch)

# 逐层验证
X = torch.rand(size=(1, 1, 28, 28))
for layer in net:
    X = layer(X)
    print(f"{layer.__class__.__name__:12s} {tuple(X.shape)}")


# In[4]:


total = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"参数量: {total:,}")     # 约 227 万


# In[5]:


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True)
test_set  = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True)
X_all = (train_set.data.reshape(-1,1,28,28).float()/255.0).to(device)
y_all = train_set.targets.to(device)
X_te  = (test_set.data.reshape(-1,1,28,28).float()/255.0).to(device)
y_te  = test_set.targets.to(device)

net = vgg(conv_arch).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

def evaluate():
    net.eval()
    with torch.no_grad():
        tr = (net(X_all[:10000]).argmax(1) == y_all[:10000]).float().mean().item()
        te = (net(X_te).argmax(1) == y_te).float().mean().item()
    return tr, te

num_epochs, bs, n = 10, 128, X_all.shape[0]
torch.cuda.synchronize(); t0 = time.perf_counter()

for epoch in range(num_epochs):
    net.train()
    perm = torch.randperm(n, device=device)
    total_loss = 0.0
    for i in range(0, n, bs):
        idx = perm[i:i+bs]
        optimizer.zero_grad()
        loss = loss_fn(net(X_all[idx]), y_all[idx])
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * idx.numel()
    tr, te = evaluate()
    print(f"epoch {epoch+1:2d} | lr {optimizer.param_groups[0]['lr']:.4f} | 损失 {total_loss/n:.4f} | 训练 {tr:.4f} | 测试 {te:.4f}")
    scheduler.step()

torch.cuda.synchronize()
print(f"总用时: {time.perf_counter()-t0:.1f} 秒")


# In[ ]:




