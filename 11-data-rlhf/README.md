# 11 · 数据处理、合成数据与 RLHF 实操

案例：采购助手收到 P28 需求 40 件、库存 37 件、交期待确认的原文，怎样得到可用数据并学习更可靠的回答？

所有原文和候选均为本课虚构。默认偏好明确标为教师演示，不冒充真人标注。本地运行，不使用云 GPU 或付费 API。

| 顺序 | 打开的 Notebook | 你会操作什么 |
|---|---|---|
| 1 | [非结构化数据](01-unstructured.ipynb) | 看原文、清洗 HTML、邮件脱敏、精确去重、抽字段、把缺失数据送去复核 |
| 2 | [合成 SFT 数据](02-synthetic.ipynb) | 按资料分组、改写问答、校验缺口、拦截编造交期、导出 JSONL |
| 3 | [RLHF 流程](03-rlhf.ipynb) | 选择更喜欢的回答、拟合奖励分数、冻结奖励模型、用 RL 更新回答概率 |
| 可选 | [真实模型合成](04-llm-synthetic.ipynb) | 本机 Qwen 生成一个问答对，保存原始输出并审核，不合格就拒绝 |

在 VS Code 中选择项目 .venv 的 Python 内核。已有环境可直接跑；新环境在项目根目录执行 `uv sync --extra inference`。前三本只需要标准库、PyTorch 和 Matplotlib；第四本用本机已有 Qwen3-0.6B 缓存，local_files_only=True，不会自动下载。

第 1 本生成 outputs/ready.jsonl，第 2 本读取它。修改原文后先重跑第 1 本，再重跑第 2 本。第 3 本和第 4 本各自独立。重复运行会更新 outputs/ 中本课生成的结果；不会修改 raw/ 原文件。

## 动手点

- 给缺字段的记录补上真实已知的库存，观察 review 队列变化；不要把缺失自动当成 0。
- 加一种问法，确认样本数增长但独立资料数没增长。
- 修改 manual_winners 成你自己的 6 个偏好选择，从这一格开始重跑，观察奖励排序和策略概率变化。
- 查看 Qwen 原始输出，核对每个数字和交期，不要因为 JSON 合法就把它当作真实。

## 已验证及局限

- 默认 4 个原始文件清洗去重成 3 份文档；2 份可用，1 份缺库存待复核。
- 2 份独立资料生成 6 条模板问答；按来源分组，P28 进训练，A17 进测试。测试规模只够检查流程，不足以评价模型效果。
- 故意编造交期的样本被规则拦截。关键词规则仅用于本课，不能保证一般中文答案无矛盾。
- 默认 6 条演示偏好训练四个奖励分数，拟合率为 100%；这是训练集结果，无独立泛化验证。
- 四候选教学策略的候选 0 概率从 0.4 变为约 0.980。没有训练完整语言模型，使用 REINFORCE + 精确 KL，不是 PPO。
- Qwen 实际生成 47 个 token，输出合法问答 JSON，基础规则全部通过，状态仍是 needs-human-review，没有自动加入训练集。
- 第一课没有 OCR、通用 PDF 解析或语义去重。第二课模板合成和第四课真实模型合成分别标识。第三课未重复执行 SFT 阶段，初始策略是示意值。

## 工具链资料

- [InstructGPT / 经典 RLHF 论文](https://arxiv.org/abs/2203.02155)：SFT、人工比较、奖励模型与策略优化。
- [TRL 数据格式](https://huggingface.co/docs/trl/dataset_formats)：messages、偏好数据与训练器约定。
- [TRL RewardTrainer](https://huggingface.co/docs/trl/reward_trainer)：奖励模型训练。
- [Distilabel](https://distilabel.argilla.io/latest/)：合成数据生成、处理、评判与导出流程。

这些框架只是对应到实际工具链的参考；前三本把关键步骤用简单 Python 展开，没有要求先安装整套框架。

[真实 Qwen3-0.6B 与 RLHF 训练流程图](figures/qwen06b-rlhf.png)：蓝色标出全参数更新时的可训练权重；训练程序和奖励模型位于回答模型之外。

进一步追踪梯度：[12 · 真正更新小型 Qwen3](../12-transformer-rl/lesson.ipynb)。
