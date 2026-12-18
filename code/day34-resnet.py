#!/usr/bin/env python
# coding: utf-8

# In[6]:


# ================= 第 34 天 ResNet 完整脚本 =================
import time
import torch
from torch import nn
from torch.nn import functional as F
import torchvision

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("设备:", device)

# ---------- 1. 数据 ----------
train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True)
test_set  = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True)
X_all = (train_set.data.reshape(-1, 1, 28, 28).float() / 255.0).to(device)
y_all = train_set.targets.to(device)
X_te  = (test_set.data.reshape(-1, 1, 28, 28).float() / 255.0).to(device)
y_te  = test_set.targets.to(device)
print("数据:", X_all.shape, "| 显存", f"{torch.cuda.memory_allocated()/1024**2:.0f} MB" if device.type == 'cuda' else "CPU")

# ---------- 2. 残差块（use_skip 控制有无跳连接） ----------
class Residual(nn.Module):
    def __init__(self, in_ch, out_ch, use_1x1conv=False, strides=1, use_skip=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv3 = nn.Conv2d(in_ch, out_ch, 1, stride=strides) if use_1x1conv else None
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.use_skip = use_skip

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))          # 第二个 BN 后不激活
        if self.conv3 is not None:
            X = self.conv3(X)                # 形状对齐
        if self.use_skip:
            Y = Y + X                        # ★ 跳连接
        return F.relu(Y)

# ---------- 3. 组装 ResNet-18 ----------
def stage(in_ch, out_ch, num_blocks, first=False, use_skip=True):
    blocks = []
    for i in range(num_blocks):
        if i == 0 and not first:
            blocks.append(Residual(in_ch, out_ch, use_1x1conv=True, strides=2, use_skip=use_skip))
        else:
            blocks.append(Residual(out_ch, out_ch, use_skip=use_skip))
    return nn.Sequential(*blocks)

def build_resnet(use_skip=True):
    return nn.Sequential(
        nn.Conv2d(1, 64, 7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(3, stride=2, padding=1),                    # 28 → 14 → 7
        stage(64, 64, 2, first=True, use_skip=use_skip),         # 7
        stage(64, 128, 2, use_skip=use_skip),                    # 7 → 4
        stage(128, 256, 2, use_skip=use_skip),                   # 4 → 2
        stage(256, 512, 2, use_skip=use_skip),                   # 2 → 1
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(512, 10)
    )

# 形状自检
net_check = build_resnet()
Xc = torch.rand(2, 1, 28, 28)
for layer in net_check:
    Xc = layer(Xc)
    print(f"  {layer.__class__.__name__:20s} {tuple(Xc.shape)}")
print("参数量:", f"{sum(p.numel() for p in net_check.parameters()):,}")

# ---------- 4. 训练函数 ----------
def train(model, epochs=10, lr=0.05):
    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.3)
    loss_fn = nn.CrossEntropyLoss()
    n, bs = X_all.shape[0], 128

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss = loss_fn(model(X_all[idx]), y_all[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()

        model.eval()
        with torch.no_grad():
            tr = (model(X_all[:10000]).argmax(1) == y_all[:10000]).float().mean().item()
            te = (model(X_te).argmax(1) == y_te).float().mean().item()
        print(f"  epoch {ep+1:2d} | lr {opt.param_groups[0]['lr']:.4f} | 损失 {tot/n:.4f} | 训练 {tr:.4f} | 测试 {te:.4f}")
        sch.step()

    if device.type == 'cuda':
        torch.cuda.synchronize()
    return tr, te, time.perf_counter() - t0

# ---------- 5. 主实验：完整 ResNet-18 ----------
print("\n【ResNet-18 有跳连接，10 epoch】")
tr1, te1, t1 = train(build_resnet(use_skip=True), epochs=10)
print(f"结果: 训练 {tr1:.4f} | 测试 {te1:.4f} | 用时 {t1:.1f} 秒")

# ---------- 6. 对比实验：去掉跳连接 ----------
print("\n【同样 18 层但无跳连接，5 epoch】")
tr2, te2, t2 = train(build_resnet(use_skip=False), epochs=5)
print(f"结果: 训练 {tr2:.4f} | 测试 {te2:.4f} | 用时 {t2:.1f} 秒")

print("\n" + "=" * 60)
print(f"{'配置':<20}{'训练准确率':>12}{'测试准确率':>12}")
print("-" * 60)
print(f"{'有跳连接(10ep)':<20}{tr1:>12.4f}{te1:>12.4f}")
print(f"{'无跳连接(5ep)':<20}{tr2:>12.4f}{te2:>12.4f}")
print("=" * 60)


# In[ ]:




