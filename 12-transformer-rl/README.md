# 12 · 真正的小型 Qwen3：RL loss 到权重梯度

先看 [structure.ipynb](structure.ipynb) 的四张逐维度结构图（完整前向、单层 Transformer、RL loss、反向梯度），再打开 [lesson.ipynb](lesson.ipynb)，从第 1 节看参数表，再看第 3～6 节追踪形状、手算 Q 投影梯度并更新一个真实矩阵元素。

## 运行

选择项目 .venv Python 内核。本课仅用现有 PyTorch、Transformers 4.57.3 和 Matplotlib。新环境可在仓库根目录运行 `uv sync --extra inference`。使用 CPU、2 个线程，不下载模型、不访问云服务。

模型：Qwen3ForCausalLM 随机初始化，2 层，hidden size 32，MLP 64，4 个 Q 头 / 2 个 KV 头，head_dim 8，词表 9，共 18,912 参数。含真正的注意力、RoPE、MLP、RMSNorm 和共享 embedding / lm_head。不是官方 0.6B 权重的裁剪。

## 本机实际验证

- 一批 256 个回答，每条最多 2 token。隐藏状态 [256,6,32]，回答 logits [256,2,9]，选中 log 概率 [256,2]，最后得到标量 loss。
- 每个参数都有同形状且有限的梯度。第一层 Q 权重 [32,32]，手算 dQ.T @ X 与自动梯度最大差值为 0。
- 真实观察位置 Q[18,19]：旧值 0.0424291454，梯度 0.0018377628，SGD 学习率 0.05，更新为 0.0423372574。
- 独立从相同随机初值做 100 次 RL 更新，每次采样 64 个回答；完整生成 4、EOS 的概率从 0.0099562 变为 0.9871741。
- 注意力、MLP、归一化和共享词嵌入均有非零变化；保存、重载后的权重逐项相同。

输出保存在 outputs/，包括小模型 checkpoint 与 report.json；重复运行会更新本课这些输出，不接触官方模型缓存。

## 范围

这是规则奖励 REINFORCE，全参数更新，固定一道题，没有人类偏好、奖励模型、SFT 热身、PPO、KL 或独立泛化验证。它展示 RL 如何更新真正 Transformer 的原权重，不是完整 RLHF，也不说明学会了通用算术。

本地官方 Qwen3-0.6B 对照配置：28 层、hidden size 1024、Q heads 16、KV heads 8、head_dim 128、MLP 3072、词表 151936。q_proj.weight 因此为 [2048,1024]。公式一样，梯度各自与权重同形状，并非把小模型梯度搬进大模型。

数学与实现参考：[PyTorch 自动求导](https://docs.pytorch.org/docs/stable/notes/autograd.html)、[基础策略梯度](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)。Qwen3 结构对应本项目安装的 Transformers 4.57.3 实现。
