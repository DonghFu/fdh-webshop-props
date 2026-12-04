# WebShop PROPS

在 1642 的实验根目录执行 bash run.sh。启动入口将源码和 WebShop 资源复制到节点本地，使用 fdh/verl-agent 和 4 张 GPU。训练从 Qwen3-1.7B 原始权重开始，遇到共享存储 EIO 时从本实验最近的完整 checkpoint 恢复。若每卡 microbatch 2 遇到 CUDA OOM，监督进程将其调到 1 后续跑。

每步抽取 16 道 WebShop 题。每题采样 4 条 Base 轨迹，由 Qwen3.8 Flash 在线提炼 6 条规则，再采样 4 条带 skill 的 Guided 轨迹。HTTP 400 触发换题。两组各自做 GRPO。终局成功记 1，失败记 0，每个参与训练的 turn 继承该轨迹的终局奖励。动作格式无效的 turn 单独扣 0.01。同题同组的 4 条轨迹展开后，用全部训练 turn 的奖励计算均值与样本标准差，优势为 (turn 奖励 − 均值) / (标准差 + 1e-6)，赋给该 turn 的有效回复 token。策略损失使用标准 PPO clip，epsilon 为 0.2。

Guided 成功数严格高于 Base 时才对 Base 生成 token 做 OPSD。教师使用同一个 Base 前缀加 skill，学生沿用原前缀。前向 KL 在教师 top-16 和尾部桶上计算，教师停止梯度。GRPO 和 OPSD 都按轨迹的生成 token 取均值，整步共用一个归约尺度，OPSD 系数为 0.1。参考 KL 和熵正则系数见 resolved.yaml。

训练计划为 150 步，最多 30 轮。Actor minibatch 64，每卡 microbatch 2。每 5 步用 eval_panel.json 中固定的 128 题贪心评测，每 10 步例行保存。检查点写入 checkpoints/，恢复记录写入 recovery/，每题门控写入 checkpoints/props/gates/。
