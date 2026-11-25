# WebShop PROPS 四卡优化版

这个目录保存 1635 上 Qwen3-1.7B 正式续训使用的实现。优化版与基础版共享 veRL、WebShop 环境、采样器和数据处理代码，仓库用相对符号链接连接这些文件。正式参数和第 35 步恢复点见[本次续训配置](../props_webshop_online6_h30_20261124_172010_1635/attempts/resume35_memory_v1_20261125/resolved.yaml)。

## 启动新实验

从仓库根目录运行以下命令。数据、模型、索引和运行环境沿用主 README 中的准备步骤。输出目录须使用新的路径。

```bash
bash experiments/webshop_memory_v1/code/webshop_online_props/run.sh \
  --model /gemini/space/fdh/models/Qwen3-1.7B \
  --data /gemini/space/fdh/webshop-online-props-data \
  --output "/gemini/space/fdh/experiments/webshop-props-$(date +%Y%m%d_%H%M%S)"
```

追加 `--dry-run` 可查看配置。正式训练使用 4 张 A100，每步 16 题，每题先采 4 条 Base，提炼 6 条 skill，再采 4 条 Guided。最多 30 轮，Actor 全局 minibatch 64 turn、每卡 microbatch 1，teacher 前向每卡 1。每 5 步固定 128 题贪心评测，每 10 步例行保存，保留最近两次例行保存、最佳和最终 checkpoint。

## 实现与验证

- `code/webshop_online_props/trainer.py` 筛出 OPSD 权重大于零的 turn，补齐到四卡可分的数量，调用 teacher 后去掉补行，再按原索引回填。平局权重 0.125 的 Base turn 参与蒸馏。Base 和 Guided 的策略梯度继续使用组内与跨组加权优势。
- `code/es_opd/actor.py` 在该 teacher 前向路径使用有效 token 权重，省去未使用的熵计算。Actor 的 minibatch 预取通过 `--prefetch-minibatches` 开启，`--actor-microbatch 2` 可用于对照。正式续训使用默认的 microbatch 1，预取关闭。
- `webshop_online_props/deepseek.py` 和 `skills.py` 负责异常处理。某题返回 HTTP 400 后，将其记入训练黑名单，从剩余训练题补选一题，为新题重采 4 条 Base。空输出、截断或无法解析的 JSON 支持重试。完整轨迹按步和题保存在 `checkpoints/props_rollouts/`，每题的 6 条规则保存在 `checkpoints/props/online_skills/`。
- `verify_cpu.py` 检查有效位置的 teacher 分布、损失、梯度和补行回填。`probe_worker.py`、`replay_probe.py` 和 `replay_validation.py` 用同一批已归档的 turn 比较各配置。正式对照使用 128 个历史 turn，其中 47 个 turn 的 OPSD 权重大于零。[四卡对照结果](../props_webshop_online6_h30_20261124_172010_1635/attempts/resume35_memory_v1_20261125/replay_benchmark.json)
- `start.sh` 和 `run_optimized.py` 是 1635 上这一次从第 35 步恢复的专用脚本，会归档后续旧记录并回放第 36 步的样本。复现这次恢复需要服务器上的原始 checkpoint、轨迹和运行标记。该次训练在初始 6,408 题中排除了 16 题，名单随运行配置保存。[排除任务清单](../props_webshop_online6_h30_20261124_172010_1635/excluded_train_tasks.json)
