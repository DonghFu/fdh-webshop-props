# FDH WebShop PROPS

这是 1635 上 `/gemini/space/fdh` 的项目快照。当前实验将 Qwen3-1.7B 接入 WebShop 在线 skill PROPS 训练。1635 正式续训使用的 teacher 优化、四卡对照结果和启动命令见[四卡优化版](experiments/webshop_memory_v1/README.md)。

[WebShop PROPS Top-16 门控与 Beta 后验权重](experiments/webshop_gain_gate_top16/)收录固定正增益门控和 Beta 增益加权两版的实现、启动入口和评测配置。

[WebShop PROPS 动作块 OPSD 实验配置](experiments/props_webshop_gain_gate_action_only_1p7b_20261207_154248_1642/)收录 Qwen3-1.7B 正增益门控实验的生效参数和固定评测题单。

## 目录

| 目录 | 用途 |
|---|---|
| [AgentRLOPD/](AgentRLOPD/) | 训练源码、环境适配、算法实现、启动脚本、测试和项目文档。 |
| [experiments/](experiments/) | WebShop PROPS 四卡优化版、运行配置快照、固定评测题单、标量指标和逐题生成的 skill。 |
| [pre-experiment/](pre-experiment/) | WebShop 前置观察实验代码、运行脚本、skill 与汇总，用于比较 Base、在线 skill 和 SDAR skill。 |
| [verl-agent/](verl-agent/) | Linux x86-64 Conda 显式包清单、pip 安装清单以及环境重建说明。 |
| [webshop-online-props-data/](webshop-online-props-data/) | 说明如何重建训练和评测占位 Parquet。WebShop 任务由环境生成。 |

商品数据和索引放在服务器的外部资源目录，模型放在 `models/`，运行权重与逐 token 轨迹放在实验运行目录。依赖和重新连接这些资源的方法见下文。

### AgentRLOPD 内部

| 目录 | 用途 |
|---|---|
| [webshop_online_props/](AgentRLOPD/webshop_online_props/) | 当前实验入口、在线 skill 合成、轨迹采集、优势与 OPSD 接入、固定评测和 checkpoint 管理。 |
| [verl/](AgentRLOPD/verl/) | Ray 调度、vLLM 采样和 FSDP 策略更新。 |
| [es_opd/](AgentRLOPD/es_opd/) | 教师前向、top-k 支持集和蒸馏损失。 |
| [agent_system/](AgentRLOPD/agent_system/) | WebShop 等环境、动作解析、多轮交互和奖励。 |
| [benchmark/](AgentRLOPD/benchmark/)、[examples/](AgentRLOPD/examples/)、[recipe/](AgentRLOPD/recipe/)、[scripts/](AgentRLOPD/scripts/) | 基线配方、配置生成、数据预处理与启动入口。 |
| [skills/](AgentRLOPD/skills/)、[gigpo/](AgentRLOPD/gigpo/) | 固定 skill 基线与 GiGPO 相关模块。 |
| [docs/](AgentRLOPD/docs/)、[tests/](AgentRLOPD/tests/)、[docker/](AgentRLOPD/docker/)、[third_party/](AgentRLOPD/third_party/) | 框架文档、测试、容器配方和随项目分发的第三方源码。 |
| `outputs/` | Hydra 在运行时生成的日志和配置。 |

## PROPS 如何接入

1. [run.sh](experiments/webshop_memory_v1/code/webshop_online_props/run.sh) 选择 `verl-agent`、Java 和四张 GPU。[launch.py](experiments/webshop_memory_v1/code/webshop_online_props/launch.py) 加载 WebShop GRPO 配方，添加 PROPS 与 ES-OPD 配置。
2. [main_sdar.py](AgentRLOPD/verl/trainer/main_sdar.py) 根据 `algorithm.props` 安装 `OnlineWebshopTrainer`。[collector.py](AgentRLOPD/webshop_online_props/collector.py) 复用 veRL 的生成 worker 和 WebShop 交互接口。
3. [skills.py](AgentRLOPD/webshop_online_props/skills.py) 每步采 16 题，每题从头采 4 条 Base。DeepSeek 根据任务、关键动作、反馈和成败生成 6 条 skill，再从头采 4 条 Guided。同题下次采到时重新生成。每步按题保存 16 个 JSON。
4. 轨迹回报为成功指示值减去每个无效动作 0.01。优势为 `0.8 × (R − 本组 4 条平均回报) + 0.2 × (R − 同题 8 条平均回报)`。它沿该轨迹广播到有效响应 token。Actor 全局 minibatch 按 turn 切分；[dp_actor.py](AgentRLOPD/verl/workers/actor/dp_actor.py) 使用 PROPS 的轨迹归一化权重。
5. [trainer.py](experiments/webshop_memory_v1/code/webshop_online_props/trainer.py) 用同一份 skill 作为 Base 响应的 PI，调用本地 Actor 得到 OPSD 教师分布。Guided 成功率更高时权重取成功率差，相等时为 `0.125`，低于 Base 时为 0。Guided 策略系数 0.3，蒸馏系数 0.1。
6. [panel.py](AgentRLOPD/webshop_online_props/panel.py) 统一目标顺序并按规范化指令去重，划分训练与评测。[checkpoint_policy.py](AgentRLOPD/webshop_online_props/checkpoint_policy.py) 管理最佳、最近两次例行保存和最终 checkpoint。

## 当前正式运行配置

| 项目 | 值 |
|---|---|
| 模型、硬件 | Qwen3-1.7B，4 × A100 40 GiB，vLLM TP 2，FSDP Actor |
| 数据与检索 | WebShop 1K 商品，Lucene 索引与商品 ASIN 一致。初始划分为 6,408 个训练任务、500 个留出任务。本次续训起始排除 16 题，训练池为 6,392 题 |
| 训练预算与采样 | 150 步，每步 16 × (Base 4 + Guided 4)，最多 30 个环境 turn |
| 长度 | prompt 4096 token、response 512 token、环境历史 2 轮 |
| Actor | 全局 minibatch 64 turn，每卡 microbatch 1，minibatch 预取关闭，学习率 1e-6，优化器 CPU offload |
| 其他前向 | rollout 和参考策略 logprob 每卡 microbatch 各 4，OPSD 教师前向每卡 1，top-k 128 |
| vLLM | 显存参数 0.45，训练 temperature 1.0 |
| 评测 | 每 5 步固定且与训练互斥的 128 题，贪心解码 |
| 保存 | 每 10 步例行保存，其他评测步刷新最佳也保存。保留最佳、最近两次例行和最终 checkpoint |

## 运行

在 Linux x86-64 GPU 主机按 [依赖清单](verl-agent/) 重建 `verl-agent`，并准备 Qwen3-1.7B。将 WebShop 的 `data` 和 `search_engine/indexes` 绑定到同一 1K 商品目录与索引。对应位置位于 `AgentRLOPD/agent_system/environments/env_package/webshop/webshop/`。用 [占位文件说明](webshop-online-props-data/) 生成训练和验证 Parquet，并通过运行环境配置 `LLM_JUDGE_API_KEY` 或 `DEEPSEEK_API_KEY`。

在原服务器上启动新的优化版实验。

```bash
cd /gemini/space/fdh
bash experiments/webshop_memory_v1/code/webshop_online_props/run.sh \
  --model /gemini/space/fdh/models/Qwen3-1.7B \
  --data /gemini/space/fdh/webshop-online-props-data \
  --output /gemini/space/fdh/experiments/props-webshop-online-$(date +%Y%m%d_%H%M%S)
```

可追加 `--dry-run` 查看解析后的配置。换目录时用 `WEBSHOP_VERL_ENV` 指定环境前缀，并显式传入 `--model` 和 `--data`。运行时的 `resolved.yaml`、`eval_panel.json` 位于实验根目录，生成的 skill、轨迹和指标位于 `checkpoints/`。
