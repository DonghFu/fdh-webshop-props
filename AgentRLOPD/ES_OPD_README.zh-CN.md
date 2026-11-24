# ES-OPD：可上传的 SDAR 实现

本目录在已有 SDAR 上实现你的论文主线：**原有 GRPO + 同一次优化器更新中的 ES-OPD 辅助损失**。每轮采样后先固定教师分布、学生熵、路由、α 和 λ，再进行 PPO 更新。没有 RISE 式第二次 Adam 更新，也没有把熵权重乘进 GRPO advantage。

目标环境：Linux，8 × H100，已配置好的 `verl-agent` conda 环境。直接上传整个 `SDAR` 目录；所有新增代码已在目录内。启动脚本从自身位置确定项目根目录，并设置 PYTHONPATH，防止误用旧目录安装的 verl。

## 1. 上传后先运行这组命令

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl-agent
cd /你上传的位置/SDAR

# 默认使用论文计划中的 3B；改成服务器实际已有的模型目录即可。
export MODEL_PATH=/gemini/space/sqs1/models/Qwen2.5-3B-Instruct
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld

# 先检查依赖、8 张可见 GPU 和本地路径，准备环境占位数据。
bash examples/es_opd/run.sh --check

# 两轮冒烟：每轮验证并保存检查点，ALFWorld 临时缩短为 8 个交互步骤。
bash examples/es_opd/run.sh --smoke --name esopd_smoke
python -m es_opd.check_run checkpoints/esopd_smoke

# 验证断点恢复：继续到第 3 轮。
bash examples/es_opd/run.sh --smoke --name esopd_smoke --resume \
  trainer.total_training_steps=3
python -m es_opd.check_run checkpoints/esopd_smoke --minimum-steps 3

# 正式训练：150 轮、每轮 16 个任务 × 8 条轨迹、50 步交互上限。
bash examples/es_opd/run.sh --preset full --seed 0 --name esopd_full_s0
```

如果沿用之前 sqs1 上的 1.5B，设置 `MODEL_PATH=/gemini/space/sqs1/models/Qwen2.5-1.5B-Instruct`，其余命令相同。7B 同样只需修改路径。Qwen3 模型名包含 `qwen3` 时，自动沿用原 SDAR 的 `enable_thinking=false` 设置。

无需重装 torch、vLLM 或整个 conda 环境；本实现没有新增训练依赖。默认只记录控制台和本地文件，不需要 W&B 密钥。如果要使用 W&B，在末尾追加 `"trainer.logger=['console','wandb']"`。不自动下载模型、不自动启动检索服务。

`--print-command` 仅解析、校验并打印训练配置，不启动 Ray/GPU。`--check` 检查运行环境但不训练。已存在的非空实验目录默认拒绝覆盖；续训使用 `--resume`，改变方法或参数使用新的 `--name`。续训要求 ES-OPD 配置与检查点完全一致。

初始 actor / log-prob / distribution 的每卡微批次为 1，TP=2、SP=1；优先确保稠密 LM logits 的显存可控。可在冒烟通过后提高微批次，但固定比较实验中的设置。此配置是运行起点，不是经过 H100 性能调优的吞吐最优值。

### 初始化报错与日志（2026-09-20 修正）

初版启动器错误地组合了 `enforce_eager=False` 与 `free_cache_engine=True`，触发本仓库 vLLM 后端的断言。已改为两者均为 True，并增加初始化前的配置校验。断言原错误消息的括号说明与布尔条件不一致；正确含义是释放缓存时必须启用 eager 模式，即关闭 CUDA graph。

旧上传包无需立即替换，在原命令末尾追加 `actor_rollout_ref.rollout.enforce_eager=True` 即可避开此断言。初始化失败没有可恢复检查点，请用新实验名保留旧日志：

```bash
bash examples/es_opd/run.sh --smoke --name esopd_smoke_fix1 \
  actor_rollout_ref.rollout.enforce_eager=True && \
python -m es_opd.check_run checkpoints/esopd_smoke_fix1
```

`run.sh` 已内置保存训练子进程 stdout/stderr 到 `checkpoints/<实验名>/train.log`，包括初始化异常；不必额外 tee 才能保存训练日志。依赖预检发生在该日志打开之前，若还要保留启动器预检输出，可用 `set -o pipefail` 后将整条启动命令的 `2>&1` 接到 `tee`。`iteration_metrics.jsonl` 要到一轮训练完成后才出现，初始化失败时不存在是正常现象；先排查 `train.log`，训练成功再运行检查工具。

## 2. 实际实现的数学定义

令 p 为学生在原始上下文的分布，q 为**同一轮、同一模型参数**在特权上下文的分布。q、所有权重及 α 都停止梯度；只更新 p。默认温度为 1，与采样和 old_log_probs 一致。

1. H 是完整词表上的学生熵。D 默认是 `KL(q||p)`，是非负分布散度；采样 token 的带符号 gap `log q(y)-log p_old(y)` 只用于信任门。二者不能混用。
2. 在整个真实 rollout 批次上，对 H 和 D 分别做 masked min–98% 分位归一化到 [0,1]，屏蔽补齐行，常量统计量映射到 0。阈值默认均为 0.5，D 另有 `1e-6` 的原始尺度下限。这些是明确的实现选择，可调，不是论文已验证的最优阈值。
3. `s = h + d - h*d`；`trust = sigmoid(5*gap)`；`selection = sigmoid(5*(s-0.5))`；`intensity = sigmoid(5*(0.5-h))`。
4. 四区基准权重为 Q1=0.5、Q2=0、Q3=1、Q4=0；最终 `w = zone_weight * trust * selection * intensity`。Q2/Q4 的蒸馏梯度严格为 0；负 gap 的 Q3 软衰减。正 gap 也经过平滑门控，不保证精确等于 1。
5. `alpha = clip(0.1 + 0.8*h, 0.1, 0.9)`。使用 ABKD 的 `alpha+beta=1` 子族，**alpha 是教师 q 的指数**：

   `D_AB(q,p;alpha) = [1 - sum(q**alpha * p**(1-alpha))] / [alpha*(1-alpha)]`

   alpha→0 为 RKL `KL(p||q)`，alpha→1 为 FKL `KL(q||p)`。默认 0.1/0.9 保留安全余量；不是独立搜索两个自由参数的完整 ABKD 超参数空间。
6. 每轮真实 token 平均熵取 EMA（衰减 0.9），`delta = EMA_k - EMA_(k-1)`；`lambda = 0.01 * sigmoid(-delta/0.02)`。第一轮 delta=0，所以 lambda=0.005；熵上升时减弱，下降时增强，永不超过 0.01。状态随 checkpoint 保存和恢复，不在微批次中重复更新。
7. 辅助损失为 `lambda * sum(w*D_AB) / 真实有效响应token数`。分母不按选中 token 数重归一化，从而保留“少蒸、弱蒸”的意义。在一个 DP minibatch 上计数，再按 FSDP 平均梯度规则缩放，避免微批次长度改变辅助损失。

相对原思路文字中的公式，做了三个必要的语义修正：原 `sigmoid(κs)` 在 s=0 时不等于零，因此另设 Q2/Q4 屏蔽；原 `sigmoid(-αh)` 在 h=0 时只有 0.5，因此使用中心化强度门；原正号熵变化调度会在熵上升时增强蒸馏，因此改为负号。这里遵循你对行为的描述，并将选择写清楚供论文使用。

**分布近似必须在论文中交代：**为避免传输和缓存 B×R×V，教师选择 top-K（默认 128）词表类别，师生在**相同 K 个 ID + 一个精确剩余概率桶**上计算 D 和 AB 损失。剩余桶通过完整 logits 的 logsumexp 计算，梯度可传至尾部。它是 K+1 类聚合分布的精确散度，但不是完整词表的精确散度；尾部内部差异会被隐藏。记录双方 tail mass，至少比较 K=64/128/256。学生熵仍是完整词表熵。Q4 屏蔽省去的是其辅助分布投影／梯度，不会省掉 GRPO 共用的模型前向。

Q3 表示“低熵且师生分歧”，不等于已经证实学生错误；技能教师也可能错误。负 gap 门控是启发式信任约束，不是教师正确性的证明。

## 3. 教师与对照实验

默认 `teacher_source=skills`，复用 SDAR SkillProvider、技能文件和任务映射。任务专属技能放在通用技能前，避免 384-token hint 预算只剩通用策略；超长 hint 保留头尾。教师前缀有独立预算，保证长历史不会把技能完全截掉。学生响应 token 原样保留，不解码后重新分词。

同组成功轨迹：追加 `algorithm.es_opd.teacher_source=peer`。用真实环境成功标记，在同一个 uid 组内取原始采样顺序第一条成功轨迹的逐轮 agent response，给失败轨迹提供提示；全组失败时回退到二元结果标记。成功轨迹自身只接收成功标记。提示经过同样的长度预算，不能视为完整轨迹重放。`teacher_source=outcome` 可单独测试二元结果提示。不会把验证集轨迹用于训练教师。

| 预设 | 改动／用途 |
|---|---|
| `full` | 全部 ES-OPD 组件 |
| `grpo` | 关闭全部自蒸馏；保留共同的补齐修正 |
| `sdar` | 原 SDAR 采样 gap 损失和原教师构造；λ=0.01 |
| `sdar_matched` | SDAR 损失，但教师上下文与 ES-OPD 完全一致，排除提示构造混杂 |
| `no_intensity` | 去掉低熵强度门 |
| `no_divergence_axis` | 仅由学生熵选取位置，不再恢复低熵 Q3 |
| `no_gap_gate` | 去掉负 gap 信任衰减 |
| `fixed_alpha` | α 固定为 0.5 |
| `teacher_alpha` | 仅 α 改由教师熵调度，路由仍由学生熵决定 |
| `fixed_schedule` | λ 固定为 0.01 |
| `uniform` | 所有有效 token 的 w=1，仍保留动态 α 和 λ |
| `soft_or` | 仅 Soft-OR 权重 + 固定 RKL + 固定 λ；是 TIP 思路对照，不冒称原 TIP 全套复现 |
| `fkl` / `rkl` / `jsd` | 固定对应散度，其余保持全方法 |
| `turn` | 每个响应回合平均 h/d 决定路由和 α，gap 信任仍为 token 级 |

```bash
# 建议先做 0/1/2 三个随机种子下的主对比；这是串行队列，不会抢占同一组 GPU。
for seed in 0 1 2; do
  for method in grpo sdar sdar_matched full; do
    bash examples/es_opd/run.sh --preset "$method" --seed "$seed"
  done
done

# 三因子、方向和训练节律消融示例。
bash examples/es_opd/run.sh --preset no_intensity --seed 0
bash examples/es_opd/run.sh --preset no_divergence_axis --seed 0
bash examples/es_opd/run.sh --preset fixed_alpha --seed 0
bash examples/es_opd/run.sh --preset teacher_alpha --seed 0
bash examples/es_opd/run.sh --preset fixed_schedule --seed 0

# 动态 λ 首轮为 0.005，也应比较相同量级的固定强度，避免把强度差异当成节律收益。
bash examples/es_opd/run.sh --preset fixed_schedule --name fixed005_s0 algorithm.es_opd.coef=0.005
bash examples/es_opd/run.sh --name topk256_s0 algorithm.es_opd.topk=256
bash examples/es_opd/run.sh --name peer_s0 algorithm.es_opd.teacher_source=peer
```

同一模型、环境、种子和训练轮数之外，论文还应报告实际 token 数、环境交互数、GPU 小时。完整方法增加分布采集前向，不能只用“相同轮数”宣称相同计算预算。现有验证会记录 ALFWorld 各任务子类，单列 heat 成绩。基准结果、消融收益和论文中的首次性声明，均需实验与文献核实；代码没有预设正面结果。

## 4. Search 和 WebShop

```bash
# Search 复用服务器已经处理好的 Search-R1 parquet 与已运行的检索服务。
export TRAIN_DATA=/实际路径/searchR1_processed_direct/train.parquet
export VAL_DATA=/实际路径/searchR1_processed_direct/test.parquet
export SEARCH_URL=http://127.0.0.1:8000/retrieve
bash examples/es_opd/run.sh --env search --smoke --name search_smoke
bash examples/es_opd/run.sh --env search --preset full --seed 0
unset TRAIN_DATA VAL_DATA SEARCH_URL

# WebShop 复用原项目环境实现，需要其商品数据、搜索索引等资源已配置。
bash examples/es_opd/run.sh --env webshop --smoke --name webshop_smoke
bash examples/es_opd/run.sh --env webshop --preset full --seed 0
```

ALFWorld/WebShop 的默认 text parquet 是环境占位符，使用与原 `examples.data_preprocess.prepare` 相同的有效字段直接生成，免去无关 Geometry3k 下载。Search 使用真实 QA 数据，不会生成占位数据。若 WebShop 资源放在旧项目中，需要按原 WebShop 说明将数据／索引放到新目录对应位置或建立指向现有资源的链接；这些外部数据不在上传包中。

## 5. 日志、验证与实现边界

每个实验的 `checkpoints/<实验名>/` 包含：

- `es_opd_resolved.yaml`、`launch.json`：解析后的配置与实际启动命令。
- `train.log`：完整控制台输出。
- `es_opd_metrics.jsonl`：更新前、未做显示舍入的全局四区比例、负 gap 比例、权重、散度、tail mass、熵和 λ。此文件出现不代表一次训练已经完成。
- `iteration_metrics.jsonl`：完成更新及当轮验证后的指标，含 actor 梯度、辅助损失、环境成功率和耗时。`update_q*_loss_sum` 经原 verl 指标聚合后是 worker/microbatch 求和量的平均，不能误读成全局 loss 总和；路由比例以 driver 指标为准。
- `global_step_N/es_opd_state.json`：熵调度器状态和方法配置，与原模型／优化器 checkpoint 一起保存。

`python -m es_opd.check_run <实验目录>` 要求至少两轮完成、有 actor 更新、有最终检查点、指标有限、四区比例正确、被屏蔽区域权重为零。它不能代替收敛或性能评估。若选择率为零会提示检查阈值；零选择不强行制造 Q3。

本地 CPU 测试：`python -m pytest es_opd/tests -q`（若环境没有 pytest，仅需安装 pytest；测试另使用训练环境已有的 torch、einops、hydra-core、tensordict）。数值测试包括 ABKD 端点／梯度，集成测试提取实际 actor 方法体并使用微型 CPU 模型执行，覆盖去填充预测位置、联合优化、微批次归一化、真实样本与补齐样本处理。另有两个 CPU 进程的 Gloo/DDP 测试，在两侧有效 token 数不等且含全屏蔽样本的情况下，验证辅助更新与单进程完整批次一致。它们**不是** Ray/FSDP/FlashAttention 的 8 卡实测。

当前支持文本 causal LM、完整参数训练、FSDP/FSDP2、SP=1、非融合 logits、固定微批次、token-mean。配置不符合时提前报错。多模态、LoRA、序列并行及 fused-logits 未接入，不会静默更换算法。

这是 **SDAR 主线实现**，支持技能与成功同伴两类特权上下文。没有额外接入 RISE 参数外推，也没有重写 AgentOPSD/StepOPSD 的优势乘子训练器；那会是不同的实验骨架，不能把同组成功提示等同于完整 StepOPSD 复现。原项目的已有入口保留。

代码复用来源：SDAR 本地基线提交 `308153b`（[ZJU-REAL/SDAR](https://github.com/ZJU-REAL/SDAR)）。ABKD 公式对照官方 [ghwang-s/abkd](https://github.com/ghwang-s/abkd) 的 `distillation_llm/distillm/losses.py`，参考提交 `027ec2621aad678b94587bb36cab9a16b8a05fed`；仅实现需要的数学子族，没有复制其训练框架。保留原目录的许可证与版权文件。
