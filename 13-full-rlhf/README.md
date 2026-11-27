# 13 · 完整的小型 RLHF 后训练实验

打开 [lesson.ipynb](lesson.ipynb)，使用仓库 `.venv` Python 内核，从上到下运行。CPU 即可，不下载模型，不连接云 GPU。

这课串起 SFT → 候选回答 → 偏好标签 → Transformer 奖励模型 → PPO-Clip → 参数变化与保存重载。代码直接放在 Notebook 中，没有训练框架封装或异步通信。

## 学习顺序

1. 看四个模型的结构表：Actor、Reference、Reward、Critic。
2. 用两道题的示范做 SFT，观察两种正确表达的概率。
3. 第 4 节选择更喜欢的回答。默认 `USE_MY_LABELS=False` 使用明确标注的教学演示偏好；改为 `True` 后输入 A/B，保存你自己的标注。
4. 训练奖励模型：偏好对只用于训练评分器，PPO 读取的是评分器输出。
5. 看 PPO 的 `old_logp`、Reference、KL、return、value、advantage、ratio 与 clip。
6. 比较权重、回答概率和曲线；验证 RM/Reference 冻结及 Actor/Critic 更新。

## 必须知道的简化

- 从随机初始化的 18,880 参数 Qwen3 做 SFT，未加载预训练语言模型。
- 只有两道固定题、四种回答。每个回答由一个自定义 token 表示，生成一步即终止；所有阶段使用同一个受限四选一分布。
- 保留真实的 SFT、偏好奖励模型训练和 PPO 更新，但没有长回答的多步 GAE、EOS mask 或独立测试集。
- 偏好排序准确率是训练集指标；结果不能证明语言能力、泛化或大规模 RLHF 效果。
- 参考模型固定在 SFT 结束时；PPO 的旧 log 概率每轮采样后刷新，两者不同。
- 使用独立 Critic。Actor 的结构没有增加 RL 层，原 Transformer 权重被全参数更新。

模型、个人标注与报告保存在忽略提交的 `outputs/`。修改个人偏好后，从第 4 节开始顺序重跑；第 6 节会恢复 SFT Actor，再做 PPO。

参考：[InstructGPT](https://arxiv.org/abs/2203.02155)、[PPO-Clip](https://spinningup.openai.com/en/latest/algorithms/ppo.html)。

## 本机验证（2026-11-27）

Notebook 全部单元格运行通过，训练计算约 7 秒。演示标签下，RM 训练集排序准确率 100%；两道题的完整正确回答概率分别从 49.96% / 49.93% 提升到 93.16% / 93.44%；学习到的奖励期望 0.6889 → 0.9400。参数形状/梯度一致、冻结模型不变、Actor/Critic 更新以及保存重载检查通过。Notebook 保留实际输出与两组图。
