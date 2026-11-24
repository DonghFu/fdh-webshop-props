# ES-OPD v2：固定评估、修正归一化、降低前向开销

这是一组供验证的实现修正和可选实验预设，不是已在 H100 上验证提点的新结果。原有不带 `--v2` 的启动方式保留；旧 checkpoint 不用于恢复新方法。请使用新的实验名。

## 目前证据与判断

- 原 run：150 步约 31 小时，最高记录 step 145 为 74.22%，最后一步 64.84%。这两个记录的评估任务组成并不固定，不能据此认定最后五步发生训练崩溃。
- 原 ALFWorld worker 只在构造时设置 seed，之后 reset 会继续切换任务；验证采样温度为 0.4。固定训练 seed 不等于每次验证使用相同任务。
- active token 约 4.2%–5.6%；Q3 中负 sampled gap 比例约 85.7%–89.4%；全体有效 token 上平均权重约 0.0027–0.0040。硬筛选、gap 门、强度门再乘全局系数，会共同压低蒸馏信号。
- 负 gap 只表示教师降低了当前采样 token 的概率，不等于教师更差，也不证明教师一定正确。它可能恰好是纠正学生错误所需的信号，值得移除该门做对照。
- 旧 `aux_loss_scaled` 是各微批次贡献再平均后的日志值，不能直接看成完整 minibatch 的 loss，更不能当作辅助梯度/GRPO 梯度之比。
- top-128 的平均尾部质量约 0.1%–0.5%，目前优先级不是扩大 K。小尾质量仍不能保证所有 token 的 KL 近似误差都小。

## 实现变更

| 部位 | v2 行为 |
|---|---|
| `es_opd/trainer.py` | 学生分布前向同时提供 old log probability 和 entropy，去掉一次重复学生前向；教师分布在该轮更新前冻结 |
| `verl/workers/actor/dp_actor.py` | PPO/参考 KL 等 token-mean 项使用整个数据并行 minibatch 的有效 token 分母，辅助项可选全局权重和分母 |
| `agent_system/environments/env_package/alfworld/envs.py` | 评估 worker 固定单个任务，每次 reset 重置相同环境 seed，并检查实际 gamefile |
| `es_opd/evaluation.py` | 固定任务列表和哈希写入 `eval_panel.json`；固定 panel seed=1000，与训练 seed 分离 |
| `es_opd/launch.py` | actor micro=4，分布前向 micro=4，old/ref logprob micro=8；greedy 评估；每 10 步评估并保存 |
| `es_opd/report.py` | 汇总阶段耗时、最高/最后成功率、对应 checkpoint 是否存在，以及路由指标 |

旧版 PG 先对每个微批次做 token mean，再平均微批次。长度不等时，micro=1 与 micro=4 得到不同样本权重。v2 对每个 micro 的 mean 乘该 micro 的有效 token 数，再除全局有效 token 数，并补偿数据并行梯度平均。所有 `--v2` 基线也应用同一修正。

v2 固定评估默认使用同一 split 中 128 个不重复任务；smoke 使用其中 16 个。smoke 与正式训练使用独立占位数据目录，避免批次数错误。此协议不同于旧截图的验证协议，旧 76.6/77.3 只能作历史参考，需重新跑匹配基线。用于开发选参的 panel 不能同时充当无偏的最终论文测试集；最终按声明的基准协议在独立测试集评估。

## v2 诊断目标

学生分布为 p，教师为同一轮更新前参数、带 skill 上下文的 q。没有额外教师模型，也没有先 GRPO 更新再构造教师的第二阶段。

先计算词表熵 H(p)、分布分歧 KL(q||p)，在整个 rollout 的有效 token 上分别用 min 到 98% 分位数归一化为 h、d。分布使用教师 top-128 token 加一个精确尾质量桶。

路由版保留 Q1（高熵、高分歧）和 Q3（低熵、高分歧）：

    b_t = 0.5 * 1[Q1] + 1.0 * 1[Q3]
    w_t = b_t * sigmoid(5 * (h_t + d_t - h_t*d_t - 0.5))

默认阈值 h>0.5、d>0.5；高分歧还要求原始 KL>1e-6。移除 sampled-gap 门和偏向低熵的 intensity 门。均匀版直接令有效 token 的 w=1。

    L_aux = 0.001 * sum_t(w_t * KL(q_t || p_theta,t)) / max(sum_t(w_t), 1e-8)
    L_total = L_GRPO + L_ref_KL + L_aux

所有和都在整个数据并行 minibatch 上计算，padding 权重为零。所有权重、教师分布、路由选择 stop-gradient。无选中 token 时辅助项为零。每个 PPO minibatch 仍只有一次联合 optimizer step。

此归一化把“学哪些 token”和“整体辅助强度”分开；它会改变原方法，不能把旧系数直接搬来比较。0.001 是待检验起点，不是最优值。可再试 0.0003、0.003，每次使用新实验名。

## 实验顺序

1. smoke 两步，检查真实环境/显存/日志/保存链路。smoke max_steps=8，不用于判断正式任务成功率。
2. 先用 20 步正式 horizon=50 检查耗时及损失稳定性，比较 v2 GRPO 和 v2 routed FKL；不根据短跑成功率决定最终方法优劣。旧曲线到 145 步才达到最高记录。
3. 匹配预算跑 150 步：GRPO、SDAR matched teacher、均匀 FKL、路由 FKL。相同初始模型、训练 seed、任务 panel、学习率、采样数和评估频率。
4. 若路由 FKL 稳定优于均匀 FKL，再比较 `ab_route_v2`，只改变散度为动态 alpha 的 AB。之后才单独验证熵调度、gap 门、intensity 门的贡献。
5. 候选胜出后至少训练 seed 0/1/2；开发 panel 保持不变。报告最终点、按开发集选出的 checkpoint 的独立测试表现及均值/波动。不要只拿一次最高值和基线最终值比较。

`sdar_matched` 复用相同教师上下文构造，但保留 SDAR 自身的样本 token 损失；不能把它声称为原论文全部设置的复现。需要原教师流程时使用 `--preset sdar`，单独标明差异。

## 上传与启动

上传 `ES-OPD_v2_patch.tar.gz` 到 `/gemini/space/sqs1/`，在没有训练进程使用该目录时覆盖源代码。补丁只含源代码、配置和说明，不包含 checkpoint 或训练日志。旧完整 v1 包可用于保留旧实现。

```bash
conda activate verl-agent
cd /gemini/space/sqs1
tar -xzf ES-OPD_v2_patch.tar.gz
cd /gemini/space/sqs1/SDAR

bash examples/es_opd/run.sh --v2 --smoke --preset fkl_route_v2 --name v2_smoke_s0 && \
python -m es_opd.check_run checkpoints/v2_smoke_s0
```

默认模型和 ALFWORLD_DATA 路径与原服务器一致，无需重新安装依赖。已显式设置 TRAIN_DATA/VAL_DATA 时，验证文件必须正好包含一个验证 batch 的占位行；不需要自定义数据时先 `unset TRAIN_DATA VAL_DATA`，启动器会生成专用占位文件。

先比较两个 20 步的耗时短跑：

```bash
bash examples/es_opd/run.sh --v2 --preset grpo --name v2_grpo_cost_s0 trainer.total_training_steps=20
bash examples/es_opd/run.sh --v2 --preset fkl_route_v2 --name v2_route_cost_s0 trainer.total_training_steps=20
python -m es_opd.report checkpoints/v2_grpo_cost_s0
python -m es_opd.report checkpoints/v2_route_cost_s0
```

正式对照命令，默认各 150 步；按资源预算逐个运行：

```bash
bash examples/es_opd/run.sh --v2 --preset grpo --seed 0 --name v2_grpo_s0
bash examples/es_opd/run.sh --v2 --preset sdar_matched --seed 0 --name v2_sdar_s0
bash examples/es_opd/run.sh --v2 --preset fkl_uniform_v2 --seed 0 --name v2_uniform_s0
bash examples/es_opd/run.sh --v2 --preset fkl_route_v2 --seed 0 --name v2_route_s0
```

按证据再添加：

```bash
bash examples/es_opd/run.sh --v2 --preset ab_route_v2 --seed 0 --name v2_ab_s0
bash examples/es_opd/run.sh --v2 --preset fkl_route_v2 --seed 0 --name v2_route_c0003_s0 algorithm.es_opd.coef=0.0003
```

如果 micro=4 显存不足，分别把 actor micro、forward_micro 和 old/ref micro 调低；v2 修正了微批次导致的归一化变化。不要同时调训练 batch、rollout n 或 horizon 来解释方法的提速。

原运行结束后可直接读取旧日志，不需要重跑：

```bash
python -m es_opd.report checkpoints/esopd_full_s0
```

请截图报告输出，尤其 `gen / old_log_prob / teacher_forward / ref / update_actor / testing / save_checkpoint`。旧最高 step 145 可能没有保存模型，报告会检查 actor 目录；指标记录本身无法恢复权重。

## 速度判断与限制

- 原 ES 路径多做 teacher distribution、student distribution，加上已有 old logprob 前向。v2 复用学生分布，减少一个完整学生前向，不代表消除所有蒸馏成本。
- 增加 microbatch 减少小批调用次数，但增大显存需求，实际增益必须由服务器计时验证。
- active_ratio 小不代表教师推理快：路由前仍要得到全体候选的分布。更新时仅对选中 token 投影，不会省掉 GRPO 所需的整个模型前向。
- 评估改成每 10 步减少验证开销；同时每 10 步保存，便于保留被评估的权重，会增加保存 I/O 和磁盘占用。只测训练吞吐时应扣除验证/保存，并报告相同生成 token 数下的成本；真实总成本仍应包含这些开销。
- v2 的 `timing_s/old_log_prob` 包含被复用的教师/学生分布收集；`es_opd/teacher_forward_seconds`、`student_forward_seconds` 提供内部拆分，不能与外层时间相加。总计不含启动前加载和初次训练前验证时间，wall-clock 总耗时另行报告。
- 如果时间主要在 `gen`，继续优化蒸馏只会改善部分总时间。短期不要靠减少 rollout 数、降低训练 horizon 或跳过必要训练步骤来制造不公平提速。
- 日志自动保存到每次实验目录的 `train.log`、`iteration_metrics.jsonl`，新增 `aux_loss_per_minibatch` 是每次 minibatch 辅助贡献的平均，而非梯度范数。

本地验证覆盖 CPU 核心数学、真实 actor 更新路径的微批次等价性、双进程 Gloo/DDP、固定 panel 辅助函数和 worker 测试替身。真实 Ray/TextWorld/FSDP/vLLM/8×H100 环境仍需上述 smoke 验证；不能宣称已在服务器跑通或承诺一定提点/缩短到某个倍数。
