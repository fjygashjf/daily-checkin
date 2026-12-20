# 学习状态快照
- 日期：2026-12-20｜第 35 天已完成｜连续绿格 35
- 进度：第 1~7 章全部完成，M1~M7 达成（感知器/第2章/线性回归/第3章/第4章MLP/第6章CNN/第7章现代CNN）
- 最近完成：第35天 第7章收官——ResNet保存checkpoint → 加载验证(输出差异0) → Top-3推理演示 + 模型对比总表
- 环境：Windows + Anaconda(d2l, Python3.9) + Jupyter｜书：v2 版 zh-v2.d2l.ai，引用以标题为准
- GPU：RTX 5060 Laptop 8GB（sm_120），已打通 torch 2.8.0+cu128 / CUDA 12.8 / is_available=True
- 装包：只认 cu128；可用镜像 https://mirror.sjtu.edu.cn/pytorch-wheels/cu128 ；阿里云/清华 cu128 是404，官方源易断流
- 教学偏好：每天三环节（读书带读3问 → 代码逐行讲 → 打卡收尾）；代码必须自包含可独立运行（我每天开新 notebook，不继承变量）；收尾必须给文件名+提交信息
- 坑位备忘（症状→解药）：
  · 损失恒为 ln(10)≈2.3026 且准确率=0.1 = 完全没学，不是过拟合 → 查 Sigmoid饱和 / dying ReLU / lr过大
  · momentum 把有效 lr 放大 1/(1-momentum) 倍，lr=1.0+动量0.9 等效 lr=10 必崩
  · 训练准确率也下降 ≠ 过拟合，是 lr 太大在震荡 → 降lr或加衰减
  · 书上超参不能照搬（LeNet 32×32→28×28 后 lr=0.9 失效）
  · d2l 新版无 train_ch3，训练循环一律手写；损失用 mean 不用 sum；参数用 torch.normal 一步生成；DataLoader num_workers=0
  · 设备别用全局变量，用 next(net.parameters()).device
  · BN 训练模式要求 batch×高×宽>1，自检用 batch=2 或 .eval()
  · per-channel 参数形状必须是 [1,C,1,1]
  · 推理前必须 .eval()；GPU 计时必须 torch.cuda.synchronize()
  · 小模型 GPU 可能更慢，提速三招：预载数据到显存、加大 batch、加大模型
  · 报 NameError 先 Run All；任务书必须自带数据加载、尽量单 Cell 完整脚本
- 提交惯例：代码用 feat:，笔记用 日志:（不要用 docs:）；代码 code/dayN-主题.py，笔记 logs/YYYY-MM/YYYY-MM-DD-主题.md
- 笔记格式：今日完成/学到的东西/遇到的问题/我的思考/明日计划
- 节奏：周一读书/周二代码/周三issue/周四读书/周五代码/周六日复盘
- 下一步：12-20 第7章复盘 + 下周路线（A继续第8章RNN / B转实战项目，待定）；每周日同步本文件到仓库根目录
