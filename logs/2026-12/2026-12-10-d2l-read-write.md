# 2026-12-10 周三 · Issue 日（第 26 天）

## 今日完成
- 5.5《读写文件》读完，完成张量/字典/state_dict 存取
- 复现 strict 键名不匹配报错，验证 strict=False 的部分加载
- 封装了 save_checkpoint / load_checkpoint 工具函数
- 路线 Issue 追加第 5 章进度

## 学到的东西
- state_dict 本质是 OrderedDict（"参数名 → 张量"），不含结构
- 加载必须先建同结构模型，再 load_state_dict 填充
- load_state_dict 是原地操作，不返回新模型
- strict=True 要求键完全一致；strict=False 用于部分加载（迁移学习）
- torch.save(net) 存整个对象，跨版本易失效；存 state_dict 更稳
- 标准 checkpoint 要连 optimizer.state_dict() 一起存（Adam 有动量状态）
- 加载后差异应在 1e-7 量级（浮点精度范围）

## 我的思考
- 之前训练完关掉 notebook 就全丢了，今天终于能把"成果"存下来
- 存优化器状态这点以前完全没想到，断点续训原来是这么回事

## 明日计划
- 12-11（周四读书日）：第 5 章收官，GPU 训练原理
