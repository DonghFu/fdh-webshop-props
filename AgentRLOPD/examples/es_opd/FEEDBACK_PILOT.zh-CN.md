# ESOPD-F：信号审计与十个短实验

2026-10-27 15:34回传确认：Search旧P0已完成20步；P1以及下午重新启动的烟测均因引用旧`feedback_signal_audit_4b_s0_v1/search`校准而退出。新旧签名差异仅为此前对齐修复涉及的两个评分文件。现在矩阵在启动检索/Ray/模型前检查校准，并在每个arm前复查共享代码，显示变更文件和恢复命令；本次只改启动器，不改变已完成alignment_v2审计的评分签名。Search应使用`bash examples/es_opd/run_feedback_pilot_recover.sh search`，完整环境变量由该入口设置。详见[Search失败诊断](../../analysis/feedback_search_signature_fix_20261027/report.md)。

2026-10-27后续修复：ScienceWorld P0在训练中触发严格动作token对齐异常。现支持Qwen3非标准UTF-8分片与被tokenizer忽略的词表填充ID的已验证精确对齐；其余无法验证的turn显式标unknown，保留原RL数据，关闭该turn观察目标并回退Null教师，不用整段回复冒充动作。新增失败计数与原始ID诊断。因评分源码签名变化，旧校准不能直接复用；在空闲训练机运行`bash examples/es_opd/run_feedback_pilot_recover.sh scienceworld`，会在新的alignment_v2目录重新审计，再运行1步烟测和五组20步矩阵，旧输出保留。Search共用这套对齐逻辑，需要重新启动时可将参数改成`search`。详见[对齐异常修复记录](../../analysis/feedback_alignment_fix_20261027/report.md)。这些命令不会停止其他训练进程；不要与已有任务占用同一组GPU。

2026-10-27更新。入口已接入实际 rollout、三视图冻结评分和 actor 更新；矩阵自动先运行一次 P3 的 1-update 多卡烟测，通过后再启动 P0–P4。已回传ALFWorld训练侧审计完成。ScienceWorld原始堆栈已定位并修复：训练侧审计/短实验dev包含8类任务，原汇总器却只允许正式测试集5类，导致采集和评分完成后汇总失败。现在仅显式feedback audit/train采用8类汇总，正式200题测试仍保持5类严格校验；回传196条真实turn已通过CPU验证函数回放，修复后的服务器重跑仍待确认。详见[诊断与验证](../../analysis/feedback_audit_scienceworld_fix_20261027/report.md)。新版四任务入口校验后跳过已完成审计，将已标记失败的audit目录移入failed_attempts再重试，保留冻结的数据划分。四个独立任务逐一运行，最后汇总失败并返回非零；短训练矩阵仍遇错即停。

沿用工作流程：开发机拉代码；训练机不运行 Git。以下假设两台训练机共享 `/gemini/space/sqs1`，镜像已包含 `verl-agent`、`verl-scienceworld`、`verl-webshop` 和 retriever 环境，数据/Java/模型已按此前流程准备。需要一台空闲8卡机器完成四任务审计；审计完成后，可以并行使用两台8卡机器执行两套短矩阵。不会停止旧任务、安装包或删除输出。

## 本轮固定的实验

| 组 | 动作 KD 分配 | 观察监督分配 |
|---|---|---|
| P0 | 匹配 HD | 关闭，但经过相同观察数据/旧策略评分/前向通路 |
| P1 | 匹配 HD | 均匀 |
| P2 | 匹配 HD | SOAR 论文的回合内相对**平均动作熵**权重 |
| P3 | H/D/F | H/D/F |
| P4 | H/D/F，使用打乱的 F | 使用同一打乱 F |

Search-QA 4B 五组，ScienceWorld 4B 五组，共十个20-update实验；另有两个1-update烟测，不计入十组。

所有组**独立从相同 Qwen3-4B 基础权重初始化**，不续训、也不复用前一组的优化器状态。这是新数据/新监督通路的初筛，不是从历史最好 checkpoint 接着训练。训练 seed=0，采样器/rollout seed也设为0；这不代表CUDA严格逐位复现或多种子统计结论。

源配置来自已回传记录，具体路径和 SHA 写入 `source.json` / `launch.json`：

| 任务 | 源 run ID | 保留的主要配方 |
|---|---|---|
| ALFWorld，仅审计 | 8b529dbe7b60dd9d | history2、horizon50、thinking开启 |
| ScienceWorld | aa35dcfba1ab74b4 | train batch16、group8、history2、horizon20、LR1e-6 |
| Search-QA | 5441f1eebed556cd | train batch128、group8、history4、horizon4、LR1e-6 |
| WebShop，仅审计 | 510d7ac3bc07dd2b | catalog1k、history2、horizon15；仍使用隔离的上游环境/投影 |

显式改动：基础模型重新初始化；观察/KD联合新目标；ScienceWorld恢复配方的20步KD预热关闭，KD系数固定`.001`；独立观察系数`.01`；dev32来自训练侧，初始与末步各验证一次；microbatch=1；审计16个训练侧回合、group1、无优化器更新。Search保留warmup ratio=.1，20-update预算下约为2个warmup updates，不能当作150-step学习率轨迹的同一段。

P0是**新通路的匹配HD基线**，不是历史老ESOPD分数。教师 qFull/qNull/p 在各组保持同一构造；P4只是打乱F分配值，不改变实际观察目标和qFull教师。Unknown-F使用显式Null fallback，所有组一致。

## 信号与预算的边界

- H：实际 `<action>` / `<search>` / `<answer>` 内容跨度内，全词表token熵均值；无法精确对齐就标unknown，不以整个response冒充动作。
- D：qNull与p在qFull共同top128+tail支持上的投影FKL，动作内均值；记录head coverage。
- F：`tanh(mean_action(logqFull-logqNull)/sF)`。qFull与qNull使用相同技能64-token槽、相同256-token观察槽、相同位置、相同原始因果prefix/response IDs，只替换观察槽。只允许真实的紧邻下一观察，不向教师输入reset标签、标准答案、终局reward或未来动作。
- H/D的5%–95%尺度、F的95%绝对残差尺度在16个训练回合上冻结；F尺度至少`.001`。审计原始点的`f_scale=1`是校准前记录，跨训练画图时必须用生成的calibration重算，不能直接混画。
- 原始观察超过256 tokens会截断并记录；辅助目标使用独立序列中的最多128个原始观察tokens，不把下一轮完整prompt当label。保留全部因果prefix和生成response IDs。
- 每次rollout均匀抽至多64个可对齐、有真实观察的turn做辅助目标，所有组遵循相同候选规则和seed；不以未来成功筛选。
- 第一期是**固定名义质量的分配对照**，不是辅助监督退出实验。KD在真实有policy tokens的turn上总gate质量为`.1*N`；观察在抽中的M个turn上为`.1*M`（P0为0），单turn上限4，预算归一化的零分floor=1e-8；全零分时显式记录uniform fallback。由于轨迹会分化，各组的N、M和有效tokens未必相同，必须比较实际记录，不能声称FLOPs或梯度预算完全相等。
- loss分母为每个DP minibatch的**全局真实turn数**，不除gate之和；KD先做每turn的policy-token均值，观察先做每turn的目标token均值。因此旧`.001`与此处`.001`**不等效**。P0也跑观察前向，但零观察梯度不能宣称其反向FLOPs完全匹配。
- 观察采用正向clipped likelihood surrogate，clip=.2；不修改GRPO reward/advantage，不把真实报错伪造成成功奖励。动作与观察依次backward、共同积累到一次optimizer step；每个rank/microbatch都执行两个通路，避免局部空mask造成集体通信不一致。
- 本轮关闭额外novelty/teacher-health乘子，避免引入第四种未验证路由因素。真实重复错误观察仍可学习。
- P4在同一个训练step、同data_source、同回合长度/known模式的episode之间循环置换整个F序列；单例层不能交换，记录实际交换比例，整次实验零交换则标失败。不是逐token任意打乱。

审计输出原始transition、reset信息、初始上下文hash、实际gamefile（如有）、environment slot、episode/turn、H/D/F、覆盖率、Null重复评分误差、跨episode观察交换残差、真实动作合法性及终局诊断。ALF/WebShop的parquet是模板；审计明确使用**train environment**，不声称模板行号是真实任务ID。WebShop记录初始上下文hash，未暴露原生goal index时不捏造数字ID。

审计在已知对齐turn少于8、Null-Null噪声超过`.01 nat/token`或信号低于噪声时停止，不生成通过标记。`audit_summary.json`给出覆盖、交换敏感性和成功/失败关联描述。**没有执行同状态恢复后的反事实continuation**，因此本轮不能声称验证了F的因果决策效用；这仍是后续单独实验。

## ① 开发机：拉代码

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
unset GIT_ASKPASS SSH_ASKPASS VSCODE_GIT_ASKPASS_NODE VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_IPC_HANDLE
git -c safe.directory="$PWD" pull --ff-only origin master
'
```

## ② 空闲8卡训练机：四任务信号审计

输出固定在 `checkpoints/feedback_signal_audit_4b_s0_v1/<task>`，供两台短实验机器共享。已有同名输出会拒绝覆盖。

**首次或修复后的重复启动，统一使用新入口：**

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
bash examples/es_opd/run_feedback_audits_4b.sh
'
```

它包含下列环境变量设置，无需在训练机拉Git。可在命令末尾指定任务，例如`run_feedback_audits_4b.sh scienceworld search webshop`。完成标记、校准签名、代码/模型元数据、技能、环境包、源配置或冻结划分校验不通过时，不会静默跳过。失败尝试保留在`<task>/failed_attempts/`，未标记结束或被另一启动器锁定的目录不重写。底层单任务命令重复启动时需要显式加`--skip-completed --retry-failed`；以下长命令相应包含这两个参数。

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
source /root/miniconda3/etc/profile.d/conda.sh
export MODELS_ROOT=/gemini/space/sqs1/models
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export SEARCH_DATA=/gemini/space/sqs1/datasets/searchR1
export SEARCH_PROCESSED=/gemini/space/sqs1/datasets/searchR1_processed_direct
export E5_MODEL="$MODELS_ROOT/e5-base-v2"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export PYTHONDONTWRITEBYTECODE=1
audit_root=checkpoints/feedback_signal_audit_4b_s0_v1
run_stamp=$(date +%Y%m%d_%H%M%S)_$$
mkdir -p analysis

for task in alfworld scienceworld search webshop; do
  unset JAVA_HOME JVM_PATH
  case "$task" in
    scienceworld) source examples/scienceworld_comparison/activate.sh ;;
    webshop) conda activate verl-webshop ;;
    *) conda activate verl-agent ;;
  esac
  bash examples/es_opd/run_feedback_pilot.sh audit \
    --task "$task" --output-root "$audit_root/$task" \
    --skip-completed --retry-failed \
    2>&1 | tee "analysis/feedback_audit_${task}_${run_stamp}_launch.txt"
done
'
```

Search自动启动独占的本地retriever：训练GPU0–3，检索GPU4–7。其他任务使用8张训练卡。不会停止已有进程；检测到显存已有训练负载会退出。

## ③ 训练机A：Search-QA 4B，五组串行

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl-agent
export MODELS_ROOT=/gemini/space/sqs1/models
export SEARCH_DATA=/gemini/space/sqs1/datasets/searchR1
export SEARCH_PROCESSED=/gemini/space/sqs1/datasets/searchR1_processed_direct
export E5_MODEL="$MODELS_ROOT/e5-base-v2"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export PYTHONDONTWRITEBYTECODE=1
run_stamp=$(date +%Y%m%d_%H%M%S)_$$
mkdir -p analysis

bash examples/es_opd/run_feedback_pilot.sh matrix \
  --task search --steps 20 \
  --audit-root checkpoints/feedback_signal_audit_4b_s0_v1/search \
  --output-root "checkpoints/feedback_pilot_search_4b_20_${run_stamp}" \
  2>&1 | tee "analysis/feedback_pilot_search_4b_${run_stamp}_launch.txt"
'
```

## ④ 训练机B：ScienceWorld 4B，五组串行

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export SCIENCEWORLD_CONDA_ENV=verl-scienceworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models
source examples/scienceworld_comparison/activate.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export PYTHONDONTWRITEBYTECODE=1
run_stamp=$(date +%Y%m%d_%H%M%S)_$$
mkdir -p analysis

bash examples/es_opd/run_feedback_pilot.sh matrix \
  --task scienceworld --steps 20 \
  --audit-root checkpoints/feedback_signal_audit_4b_s0_v1/scienceworld \
  --output-root "checkpoints/feedback_pilot_scienceworld_4b_20_${run_stamp}" \
  2>&1 | tee "analysis/feedback_pilot_scienceworld_4b_${run_stamp}_launch.txt"
'
```

## ⑤ 开发机：回传结果

审计失败也可以立即回传。只返回本轮配置、校准、原始审计turn/训练侧抽样turn、全量逐turn标量、loss/gradient/time、结束/错误标记；不提交模型权重。

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl-agent
unset GIT_ASKPASS SSH_ASKPASS VSCODE_GIT_ASKPASS_NODE VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_IPC_HANDLE
bash analysis/return_feedback_pilot.sh
'
```

每组有`resolved.yaml`、`launch.json`、`initial_validation.json`、`iteration_metrics.jsonl`、`feedback_metrics.jsonl`、`feedback_features.jsonl.gz`、`feedback_turns.jsonl.gz`与最终checkpoint。训练原始turn仅保留每step至多64条以限制回传体积，不能把它当完整轨迹；逐turn标量文件覆盖所有真实turn。正式成绩需以后在未参与本轮调试的官方测试集上评估，至少多个独立训练seed；本批20步、单seed开发结果不写成论文主表结论。

实现：[矩阵入口](../../benchmark/feedback_pilot_matrix.py)、[信号与独立观察序列](../../es_opd/feedback_runtime.py)、[actor更新](../../verl/workers/actor/dp_actor.py)、[CPU数值/梯度测试](../../es_opd/tests/test_feedback_runtime.py)、[数据划分与配置检查](../../benchmark/test_feedback_pilot_matrix.py)。设计及文献来源见[原设计笔记](../../analysis/esopd_feedback_design_20261026/report.md)。
