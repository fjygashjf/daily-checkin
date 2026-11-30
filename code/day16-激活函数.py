#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import matplotlib.pyplot as plt

x = torch.arange(-8.0, 8.0, 0.1, requires_grad=True)

# 画三条曲线：ReLU / sigmoid / tanh
y_relu = torch.relu(x)
y_sig = torch.sigmoid(x)
y_tanh = torch.tanh(x)

plt.figure(figsize=(10, 6))
plt.plot(x.detach(), y_relu.detach(), label='ReLU')
plt.plot(x.detach(), y_sig.detach(), label='Sigmoid')
plt.plot(x.detach(), y_tanh.detach(), label='Tanh')
plt.legend(); plt.grid(); plt.title('激活函数对比')
plt.show()

# 顺带算一下它们的梯度（对 x=0 附近）
y_sig.backward()
print('sigmoid 在接近 0 处的梯度约:', x.grad[80])   # 约 0.25（峰值）


# In[ ]:




