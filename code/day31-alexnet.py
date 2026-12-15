#!/usr/bin/env python
# coding: utf-8

# In[6]:


import time
import torch
from torch import nn
import torchvision
from torchvision import transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- 1. 数据预载到显存（CNN 要保留 4 维） ----------
transform = transforms.ToTensor()
train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True)
test_set  = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True)

X_all = (train_set.data.reshape(-1, 1, 28, 28).float() / 255.0).to(device)
y_all = train_set.targets.to(device)
X_te  = (test_set.data.reshape(-1, 1, 28, 28).float() / 255.0).to(device)
y_te  = test_set.targets.to(device)
print(f"训练数据 {X_all.shape}，显存占用 {torch.cuda.memory_allocated()/1024**2:.0f} MB")

# ---------- 2. 模型 ----------
def build_alexnet():
    return nn.Sequential(
        nn.Conv2d(1, 96, 5, stride=2, padding=2), nn.ReLU(),
        nn.MaxPool2d(3, 2),
        nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(),
        nn.MaxPool2d(3, 2),
        nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(256, 10)
    )

# ---------- 3. 训练：lr=0.01 + momentum + lr 衰减 ----------
net = build_alexnet().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)
# 每 4 个 epoch 把 lr 乘 0.5：0.01 → 0.005 → 0.0025

def evaluate():
    net.eval()
    with torch.no_grad():
        tr = (net(X_all[:10000]).argmax(1) == y_all[:10000]).float().mean().item()
        te = (net(X_te).argmax(1) == y_te).float().mean().item()
    return tr, te

num_epochs, bs = 10, 128
n = X_all.shape[0]

torch.cuda.synchronize(); t0 = time.perf_counter()

for epoch in range(num_epochs):
    net.train()
    perm = torch.randperm(n, device=device)
    total_loss = 0.0
    for i in range(0, n, bs):
        idx = perm[i:i+bs]
        X, y = X_all[idx], y_all[idx]
        optimizer.zero_grad()
        loss = loss_fn(net(X), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * idx.numel()
    tr, te = evaluate()
    cur_lr = optimizer.param_groups[0]['lr']
    print(f"epoch {epoch+1:2d} | lr {cur_lr:.4f} | 损失 {total_loss/n:.4f} | 训练 {tr:.4f} | 测试 {te:.4f}")
    scheduler.step()

torch.cuda.synchronize()
print(f"\n总用时: {time.perf_counter()-t0:.1f} 秒")


# In[10]:


lenet_acc   = 0.84      
lenet_time  = 20        
alexnet_acc = 0.88      
alexnet_time = 41.8       
# ------------------------------------------

lenet_params   = 62000
alexnet_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

print("=" * 68)
print(f"{'模型':<10}{'参数量':>14}{'测试准确率':>14}{'10 epoch 用时':>16}")
print("=" * 68)
print(f"{'LeNet':<10}{lenet_params:>14,}{lenet_acc:>14.4f}{f'{lenet_time}s':>16}")
print(f"{'AlexNet':<10}{alexnet_params:>14,}{alexnet_acc:>14.4f}{f'{alexnet_time}s':>16}")
print("=" * 68)
print(f"参数倍数: {alexnet_params/lenet_params:.0f}x")
print(f"准确率提升: {(alexnet_acc-lenet_acc)*100:.1f} 个百分点")


# In[ ]:




