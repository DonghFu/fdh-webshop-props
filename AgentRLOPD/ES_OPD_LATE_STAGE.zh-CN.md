# ES-OPD 后期路由诊断：两个受控实验

## 为什么测试

同一固定 128 任务、训练 seed 0 的五条曲线中，路由 FKL 在前 120 步的每个验证点均高于均匀 FKL；第 130、140、150 步则低于均匀 FKL。第 150 步分别为 64.84% 与 76.56%。这符合“前期筛选有利，后期稀疏蒸馏可能有害”的假设，但单次运行不能证明因果或数值不稳定。均匀 FKL 自身也有检查点间波动。

这两个新预设在第 80 步前使用与 `fkl_route_v2` 相同的损失设定。第 80–130 步线性过渡，第 130 步后保持新设定。教师、top-128 支持集、任务 panel、训练样本、GRPO 损失、优化器、基础蒸馏系数 0.001 都不变。

### A. `fkl_route_to_uniform`：只改变蒸馏的位置

令原路由权重为 r_t，有效 token 掩码为 m_t，训练步 s 的均匀占比为：

    gamma(s) = clip((s - 80) / 50, 0, 1)
    r'_t = r_t * (sum_t m_t / sum_t r_t)
    w_t(s) = (1 - gamma(s)) * r'_t + gamma(s) * m_t
    L_aux = 0.001 * sum_t w_t(s) KL(q_t || p_t) / sum_t w_t(s)

若这一 rollout 没有选中 token，则路由分量退化为均匀分量。padding 权重恒为零。原路由先归一化至与均匀权重相同的总质量；否则其平均权重约 0.03，加入少量均匀权重就会立即主导目标。第 80 步以前，缩放在最终归一化中抵消，目标与原路由版相同；第 130 步后目标与均匀 FKL 相同。中间期平滑增加均匀分量的权重。第 81 步起所有有效 token 都有微小正权重，因此 active_ratio 会立刻接近 100%，并触发全 token 分布投影；这不是预期的速度优化，后段显存/耗时应接近均匀 FKL。

注：上述权重在整个 rollout 上构造，actor 仍按每个数据并行 minibatch 的权重和归一化。`es_opd/route_active_ratio` 与 `route_weight_mean` 报告原路由值；`active_ratio` 与 `weight_mean` 报告实际送入 actor 的权重。混合后 Q2/Q4 不再是零权重，这是预期行为。

### B. `fkl_route_decay_coef`：只改变后期辅助强度

保留原路由权重，系数改为：

    lambda(s) = 0.001 * (1 - gamma(s))

第 130 步后，辅助损失为零，继续由 GRPO 与参考 KL 更新。当前实现仍执行教师与学生分布前向，因此该实验用于验证效果归因，不代表省掉了计算成本。

如果 A 明显优于 B，支持后期扩大学习覆盖范围；如果 B 更好，支持后期关闭辅助目标；若两者都不改善，需要检查教师质量、采样轨迹和评估波动。任何一个单 seed 的正结果都要复现并在独立测试集验证。不能仅凭这两个实验认定原训练“数值不稳定”。

## 上传和运行

`ES-OPD_late_stage_patch.tar.gz` 是基于此前 v2 目录的小补丁。请在当前训练进程结束后覆盖代码，避免在运行期间混用 Python 模块版本。新预设均使用新的实验名；不要以原路由 checkpoint 直接续跑一个改变了目标函数的实验。

```bash
cd /gemini/space/sqs1
tar -xzf ES-OPD_late_stage_patch.tar.gz
cd SDAR
conda activate verl-agent

bash examples/es_opd/run.sh --v2 --smoke --preset fkl_route_to_uniform --name late_mix_smoke
python -m es_opd.check_run checkpoints/late_mix_smoke
```

Smoke 只有 2 步，验证启动链路；80–130 步过渡的数值等价性由本地 CPU 测试覆盖。正式命令：

```bash
bash examples/es_opd/run.sh --v2 --preset fkl_route_to_uniform --seed 0 --name v3_route_to_uniform_s0
bash examples/es_opd/run.sh --v2 --preset fkl_route_decay_coef --seed 0 --name v3_route_decay_s0
```

预算有限时优先运行 A，随后根据结果决定是否运行 B。两者默认 150 步、固定相同任务 panel、每 10 步验证并保存。

### 从已有路由 checkpoint 分叉：推荐的省时对照

如果 `v2_route_s0/global_step_80` 的 actor、优化器、额外状态和 `data.pt` 都在，可从这个 checkpoint 分叉。分叉后的两组都在第 80 步开始，继续训练至第 150 步；不必重复跑前 80 步。保存状态包含模型、优化器、学习率调度和 actor RNG。训练环境 worker 的运行时状态并未保存在 checkpoint 中，因此不能声称每条后续轨迹与原实验完全相同，但两个新分叉从同一权重和优化器状态起步。

```bash
bash examples/es_opd/run.sh --v2 --preset fkl_route_to_uniform --seed 0 \
  --fork-from checkpoints/v2_route_s0/global_step_80 --name v3_mix_from80_s0

bash examples/es_opd/run.sh --v2 --preset fkl_route_decay_coef --seed 0 \
  --fork-from checkpoints/v2_route_s0/global_step_80 --name v3_decay_from80_s0
```

启动器要求源 checkpoint 有 `es_opd_state.json` 和 `actor` 目录，并要求新实验目录为空。加载时只允许后期模式和转换窗口不同；教师、基础系数或其他训练配置的差异都会被拒绝。源 checkpoint 不会被覆盖。初次验证会显示第 80 步性能，但 `iteration_metrics.jsonl` 只记录该分叉实际执行的第 81–150 步；报告应注明分叉起点。

希望检查过渡点，可分别读取 `iteration_metrics.jsonl` 中 `es_opd/late_stage_progress`、`es_opd/active_ratio`、`es_opd/coef`，并与每 10 步 `val/success_rate` 对齐。已有 `es_opd.report` 可汇总最好值、最后值和耗时；不要只用最高值与别的方法最后值比较。

已有 v2 checkpoint 缺少这次新增的三个可选字段时，恢复逻辑会按关闭后期模式的默认值解释它们；对后期模式不同的 checkpoint 仍会拒绝恢复。真实 8×H100、Ray/ALFWorld 尚未由本地测试覆盖，请先 smoke。
