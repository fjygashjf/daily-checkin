# 2026-12-02 周二 · 代码日（第 18 天）
## 今日完成
- 4.3《多层感知机的简洁实现》读完，回答带读 3 问
- nn.Sequential 搭建 MLP（Flatten→Linear→ReLU→Linear）跑通，测试准确率 0.83
## 学到的东西
- nn.Sequential = 模块流水线；nn.Linear 自带参数创建与初始化
- net.parameters() 一行拿到全部参数，替代手写参数列表
- CrossEntropyLoss 吃 logits，网络末尾不需要 softmax
## 遇到的问题
- 无
## 我的思考
- 从零版与简洁版准确率一致 → 框架没有魔法，只是把矩阵运算和梯度管理自动化
## 明日计划
- 12-03（周三 Issue 日）：在路线 Issue 更新进度 + 写第 4 章前半小结
