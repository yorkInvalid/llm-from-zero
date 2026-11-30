# 14 · DPO：直接用偏好更新 Transformer

打开 [lesson.ipynb](lesson.ipynb)，使用项目 `.venv` 内核顺序运行。无需下载模型或使用云 GPU；只依赖已有 PyTorch、Transformers 和 Matplotlib。

## 你会做什么

1. 用第 13 课相同种子和配置重建 SFT 起点，核对其输出分布。
2. 沿用相同偏好，或读取第 13 课保存的个人标注。
3. 拆开 DPO loss 的四个 log 概率，检查 chosen/rejected 的梯度符号与数值。
4. 直接更新 Actor 原 Transformer 权重，验证 Reference 冻结。
5. 比较 SFT、历史 PPO 与 DPO 的回答概率、KL 和 Q 权重变化。
6. 保存并重载模型，核对输出。

DPO 训练只用 Actor 与固定 Reference，不训练 RM/Critic，也不在线采样。完整回答在本课中用一个自定义 token 表示；不是自然语言长文本实验，也没有独立泛化测试。

## 实测（2026-11-30）

全部单元格运行通过，计算约 3 秒。100 步 DPO，学习率 0.0003、beta 0.1：loss 0.6931 → 0.6042，精确 KL 0 → 0.001289。两题的完整正确句式概率分别约 49.96% → 51.92%、49.93% → 51.26%。错误回答总概率各从约 0.112% 降到 0.0107%。梯度形状/解析导数、冻结 Reference、Actor 参数变化与保存重载检查通过。

loss 下降并不等于完整句式概率已大幅提升；请同时观察每类回答概率。本课保留这个现象，不以单一 loss 宣称训练完成。

## PPO 记录来源与比较限制

[ppo_baseline.json](ppo_baseline.json) 是第 13 课本机已验证结果的摘录，包含偏好、SFT/PPO 概率与 PPO 配置。该记录可提交，不含模型权重或个人标注。Notebook 验证 SFT 起点匹配，并在个人偏好与记录不同时去掉 PPO 对照。

PPO 用 40 轮×4 次策略更新，DPO 用 100 步；目标、计算量不同，这不是等预算算法排名。不能据此得出 DPO/PPO 谁更好。

运行产物保存在忽略提交的 `outputs/`。核心公式来自 [DPO 原论文](https://arxiv.org/abs/2305.18290)。
