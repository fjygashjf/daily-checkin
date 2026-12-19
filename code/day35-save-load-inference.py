#!/usr/bin/env python
# coding: utf-8

# In[4]:


# ========== 第 35 天完整脚本：训练 → 保存 → 加载 → 推理 ==========
import os, time
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("设备:", device)

# ---------- 1. 数据 ----------
train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True)
test_set  = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True)
X_all = (train_set.data.reshape(-1,1,28,28).float()/255.0).to(device)
y_all = train_set.targets.to(device)
X_te  = (test_set.data.reshape(-1,1,28,28).float()/255.0).to(device)
y_te  = test_set.targets.to(device)

# ---------- 2. 模型 ----------
class Residual(nn.Module):
    def __init__(self, in_ch, out_ch, use_1x1conv=False, strides=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv3 = nn.Conv2d(in_ch, out_ch, 1, stride=strides) if use_1x1conv else None
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3 is not None:
            X = self.conv3(X)
        return F.relu(Y + X)

def stage(in_ch, out_ch, n, first=False):
    blocks = []
    for i in range(n):
        if i == 0 and not first:
            blocks.append(Residual(in_ch, out_ch, use_1x1conv=True, strides=2))
        else:
            blocks.append(Residual(out_ch, out_ch))
    return nn.Sequential(*blocks)

def build_resnet():
    return nn.Sequential(
        nn.Conv2d(1, 64, 7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(3, stride=2, padding=1),
        stage(64, 64, 2, first=True), stage(64, 128, 2),
        stage(128, 256, 2), stage(256, 512, 2),
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(512, 10)
    )

# ---------- 3. 训练 ----------
net = build_resnet().to(device)
print("参数量:", f"{sum(p.numel() for p in net.parameters()):,}")

opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
sch = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.3)
loss_fn = nn.CrossEntropyLoss()
n, bs, epochs = X_all.shape[0], 128, 8

torch.cuda.synchronize() if device.type == 'cuda' else None
t0 = time.perf_counter()

for ep in range(epochs):
    net.train()
    perm = torch.randperm(n, device=device)
    tot = 0.0
    for i in range(0, n, bs):
        idx = perm[i:i+bs]
        opt.zero_grad()
        loss = loss_fn(net(X_all[idx]), y_all[idx])
        loss.backward(); opt.step()
        tot += loss.item() * idx.numel()
    net.eval()
    with torch.no_grad():
        tr = (net(X_all[:10000]).argmax(1) == y_all[:10000]).float().mean().item()
        te = (net(X_te).argmax(1) == y_te).float().mean().item()
    print(f"epoch {ep+1} | lr {opt.param_groups[0]['lr']:.4f} | 损失 {tot/n:.4f} | 训练 {tr:.4f} | 测试 {te:.4f}")
    sch.step()

torch.cuda.synchronize() if device.type == 'cuda' else None
print(f"训练完成，用时 {time.perf_counter()-t0:.1f} 秒，最终测试准确率 {te:.4f}")

# ---------- 4. 保存 checkpoint ----------
ckpt = {'model_state': net.state_dict(), 'arch': 'resnet18-fmnist',
        'test_acc': te, 'epoch': epochs}
torch.save(ckpt, 'resnet18_fashionmnist.pth')
print(f"已保存 resnet18_fashionmnist.pth，大小 {os.path.getsize('resnet18_fashionmnist.pth')/1024**2:.1f} MB")

# ---------- 5. 重新构建 + 加载（模拟新会话） ----------
net2 = build_resnet().to(device)
loaded = torch.load('resnet18_fashionmnist.pth', map_location=device)
net2.load_state_dict(loaded['model_state'])
net2.eval()
print("加载成功 | arch:", loaded['arch'], "| 原准确率:", f"{loaded['test_acc']:.4f}")

# ---------- 6. 验证一致 ----------
X_chk = X_te[:32]
net.eval(); net2.eval()
with torch.no_grad():
    a, b = net(X_chk), net2(X_chk)
print("两模型输出最大差异:", (a-b).abs().max().item())
print("预测是否全一致:", (a.argmax(1) == b.argmax(1)).all().item())

# ---------- 7. 推理可视化 ----------
names = ['T-shirt','Trouser','Pullover','Dress','Coat',
         'Sandal','Shirt','Sneaker','Bag','Ankle boot']
idx = torch.arange(8)
X_show = X_te[idx]
y_show = y_te[idx]

with torch.no_grad():
    probs = net2(X_show).softmax(dim=1)
    preds, confs = probs.argmax(1), probs.max(1).values

fig, axes = plt.subplots(2, 4, figsize=(13, 7))
for ax, i in zip(axes.flat, range(8)):
    ax.imshow(X_show[i].cpu().squeeze(), cmap='gray')
    ok = "OK" if preds[i] == y_show[i] else "WRONG"
    ax.set_title(f"{ok}\ntrue:{names[y_show[i]]}\npred:{names[preds[i]]} {confs[i]:.0%}", fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.show()

# ---------- 8. 单张预测接口（Top-3） ----------
def predict_one(img):
    net2.eval()
    x = img.reshape(1, 1, 28, 28).to(device)
    with torch.no_grad():
        p = net2(x).softmax(1)[0]
    vals, cls = p.topk(3)
    print(f"真实: {names[y_te[10]]}")
    for s, c in zip(vals, cls):
        print(f"  {names[c]:12s} {s.item():.2%}")

predict_one(X_te[10])


# In[ ]:




