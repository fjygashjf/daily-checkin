#!/usr/bin/env python
# coding: utf-8

# In[10]:


import torch
from torch import nn
import torchvision.models as models


class LeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Sigmoid(),
            nn.Linear(120, 84), nn.Sigmoid(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# In[9]:


def count_params(net):
    return sum(p.numel() for p in net.parameters())

le_net = count_params(LeNet())
print(f"LeNet 参数量基准: {le_net:,}")


# In[8]:


builders = {
    "LeNet(1998)":       lambda: LeNet(),
    "AlexNet(2012)":     lambda: models.alexnet(weights=None),
    "VGG11(2014)":       lambda: models.vgg11(weights=None),
    "VGG11+BN(2015)":    lambda: models.vgg11_bn(weights=None),
    "ResNet18(2015)":    lambda: models.resnet18(weights=None),
    "DenseNet121(2017)": lambda: models.densenet121(weights=None),
}

print(f"{'架构':<18}{'参数量':>14}{'相对LeNet':>12}")
print("-" * 46)
for name, builder in builders.items():
    try:
        n = count_params(builder())
        print(f"{name:<18}{n:>14,}{n / le_net:>11.1f}x")
    except Exception as e:
        print(f"{name:<18}构建失败: {e}")


# In[5]:


C = 64
p_5x5 = 5 * 5 * C * C
p_2x3x3 = 2 * (3 * 3 * C * C)

print(f"通道数 C={C} 时（输入输出同通道、不含 bias）：")
print(f"  1 个 5×5 : {p_5x5:,} 参数，感受野 5")
print(f"  2 个 3×3 : {p_2x3x3:,} 参数，感受野 5")
print(f"  省下     : {1 - p_2x3x3 / p_5x5:.1%}，且中间多一次 ReLU")


# In[11]:


for name in ["AlexNet(2012)", "VGG11(2014)", "ResNet18(2015)"]:
    net = builders[name]()
    first_conv = next(m for m in net.modules() if isinstance(m, nn.Conv2d))
    print(f"{name:<18} kernel={first_conv.kernel_size}, stride={first_conv.stride}")


# In[ ]:




