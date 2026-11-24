# 同机四卡＋四卡：4B/8B ALFWorld ESOPD环境信念路由

2026-11-05 更正：新训默认 `enable_thinking=False`，可显式加 `--no-thinking`。
11月3日版本继承历史 Route-think 的 True；仅复现该历史配方时使用 `--thinking`。
恢复旧检查点读取原始 resolved.yaml，保留其 thinking 模式。关闭模式从基础模型新训并独立命名。

2026-11-03。使用新版`examples/es_opd/run_belief_alfworld.sh`，不是旧1.7B整机入口。支持独立3-update烟测与独立150步正式训练；正式训练从基础模型初始化，不复用烟测权重。默认`--stage all`仍保留先烟测后正式训练的旧行为。

| 项目 | 4B | 8B |
|---|---|---|
| 物理GPU | 0,1,2,3 | 4,5,6,7 |
| FSDP world size | 4 | 4 |
| rollout TP | 2 | 2 |
| rollout DP副本 | 2 | 2 |
| actor/log-prob/ref/分布评分microbatch | 1 | 1 |
| vLLM memory utilization | 0.5 | 0.4 |
| Ray逻辑CPU资源 | 48 | 48 |

源码来源为已回传的4B/8B Route-think ESOPD运行；原始resolved原文与SHA保存在`benchmark/recipes/esopd_alfworld_*_route_think.yaml`和`sources.json`，没有用1.7B脚本只改模型名来代替。两者保留各自原thinking=true、训练batch16×group8、horizon50/history2、LR、KL、entropy、原skills教师和token FKL路由等。全局PPO minibatch沿用原值，FSDP按4rank拆分并增加微批累积；不是把global batch减半。每10步保存，保留最近2份actor checkpoint，避免两项同时保留全部大权重；日志与指标保留全部步骤。并行度和微批变化可能改变数值顺序，不保证逐位复现原8卡运行。

在原ESOPD上增加的环境信念规则与1.7B相同：prior0.5、gamma1、证据温度1 nat/token、倍率`1+0.5*abs(F)`；不是旧P3分支，没有观察loss或优势替换。

隔离措施：独立CUDA可见设备、独立Ray local实例及4-GPU资源声明、namespace、短临时目录、动态dashboard端口和输出目录；其他Ray内部端口由各实例动态分配。只检查本任务所选四张卡是否空闲，不要求另一任务停止；不会调用ray stop、kill无关进程或操作Git。数据准备采用文件锁，避免同时创建同一模板文件。

开发机先拉取代码。以下两段在同一台空闲8×H100训练机执行。每段内4B、8B并发，两个模型各自训练，不共享权重或梯度。先执行第一段，只烟测；检查两项通过后，再执行第二段，仅正式训练。训练机不执行Git。

**第一段：仅烟测，各3步，结束即退出**

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export MODELS_ROOT=/gemini/space/sqs1/models
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
mkdir -p analysis
pids=()
for size in 4b 8b; do
  if [[ "$size" == 4b ]]; then devices=0,1,2,3; else devices=4,5,6,7; fi
  (
    bash examples/es_opd/run_belief_alfworld.sh \
      --stage smoke --model "$size" --gpus "$devices" --ray-cpus 48 \
      --smoke-steps 3 --steps 150 --seed 0 --strength 0.5 \
      --output-root "checkpoints/esopd_belief_alfworld_${size}_split_s0_v1" \
      2>&1 | tee "analysis/esopd_belief_alfworld_${size}_split_s0_v1_smoke_launch.txt"
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
'
```

**第二段：仅正式训练，各150步**

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export MODELS_ROOT=/gemini/space/sqs1/models
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
mkdir -p analysis
pids=()
for size in 4b 8b; do
  if [[ "$size" == 4b ]]; then devices=0,1,2,3; else devices=4,5,6,7; fi
  (
    bash examples/es_opd/run_belief_alfworld.sh \
      --stage full --model "$size" --gpus "$devices" --ray-cpus 48 \
      --smoke-steps 3 --steps 150 --seed 0 --strength 0.5 \
      --output-root "checkpoints/esopd_belief_alfworld_${size}_split_s0_v1" \
      2>&1 | tee "analysis/esopd_belief_alfworld_${size}_split_s0_v1_full_launch.txt"
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
'
```

两段必须使用相同的output-root、模型、seed、strength和GPU设置。正式训练入口会核对smoke/completed.json、配置与代码SHA，以及实际记录的优势、组内多样性、环境证据与任务结果差异；任一不符就拒绝正式训练。中途更新相关代码需重新烟测。已有目录不会覆盖；重做整轮时，两段同时将`v1`改为`v2`。正式训练写入同一根目录下的`full/`，烟测写入`smoke/`。

一项失败保留诊断，不自动结束另一项；父命令等两项退出后汇总状态。烟测通过意味着管线和初始学习信号通过检查，不保证150步训练效果。

两项共同占用CPU与主存，Ray的CPU数字是调度资源声明，不是物理CPU隔离；并发不承诺单任务更快。8B的四卡显存峰值尚需真实H100烟测确认；烟测失败不会继续进入该项150步。

CPU验证包含三模型真实配置展开、原目标与global batch不变、所选设备校验、两个实际CPU子进程同时运行且设备环境不串用、独立Ray namespace/temp配置，以及回传发现两种规模。没有在本机执行H100训练。

回传仍使用`analysis/return_latest_results.sh`和`analysis/return_feedback_pilot.sh`。新方法身份为`esopd_belief`，不会覆盖历史原ESOPD。

Ray隔离参数的官方接口参考：[ray.init](https://docs.ray.io/en/latest/ray-core/api/doc/ray.init.html)。

## 显式跳过烟测：整机8卡直接训练

用户要求直接正式训练时，使用`--stage full --skip-smoke`。该模式不读取或创建smoke完成记录；仍保留模型、设备空闲、环境与数据预检。launch/completed/workflow元数据标记`smoke_check=skipped_explicitly`。默认入口及不带该参数的`--stage full`仍要求有效烟测。

下面每条独占8卡、rollout TP2。单台8卡机器上先后运行；两台机器可各跑一个。正式模型均从基础权重初始化150步。输出使用新时间戳，不覆盖旧目录。

2026-11-03恢复整机8卡的原ESOPD微批配置：actor=4、师生分布评分=4、actor log-prob=8、reference log-prob=8，4B和8B一致，直接继承已固定SHA的历史配方。此前的四卡保守配置仍为全1；1.7B入口不变。训练batch16×group8、PPO minibatch、学习率、loss、环境信念F及强度0.5保持不变。历史原ESOPD配方不含新Full/Null评分，因此增加微批后的新方法显存峰值与实际提速仍需H100运行确认，不承诺具体训练时长。已启动进程不会因拉取代码自动改变配置，以上更改只作用于更新代码后的新启动。

**4B**

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export MODELS_ROOT=/gemini/space/sqs1/models
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
run_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_${BASHPID}
mkdir -p analysis

bash examples/es_opd/run_belief_alfworld.sh \
  --stage full --skip-smoke --model 4b \
  --gpus 0,1,2,3,4,5,6,7 --ray-cpus 48 \
  --steps 150 --seed 0 --strength 0.5 \
  --output-root "checkpoints/esopd_belief_alfworld_4b_8gpu_direct_${run_stamp}" \
  2>&1 | tee "analysis/esopd_belief_alfworld_4b_8gpu_direct_${run_stamp}_launch.txt"
'
```

**8B**

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export MODELS_ROOT=/gemini/space/sqs1/models
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
run_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_${BASHPID}
mkdir -p analysis

bash examples/es_opd/run_belief_alfworld.sh \
  --stage full --skip-smoke --model 8b \
  --gpus 0,1,2,3,4,5,6,7 --ray-cpus 48 \
  --steps 150 --seed 0 --strength 0.5 \
  --output-root "checkpoints/esopd_belief_alfworld_8b_8gpu_direct_${run_stamp}" \
  2>&1 | tee "analysis/esopd_belief_alfworld_8b_8gpu_direct_${run_stamp}_launch.txt"
'
```
