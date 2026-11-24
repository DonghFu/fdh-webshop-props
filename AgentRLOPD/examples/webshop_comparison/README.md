# Qwen3-4B / 8B WebShop：七种方法，8 卡训练

**2026-10-25 ESOPD 显存修复：** 返回日志确认 1.7B 继承的 actor microbatch=8 在第一次反传 OOM。
`run_remaining.sh --methods esopd` 现对 1.7B/4B/8B 统一采用 actor/distribution microbatch=1、
logprob/reference microbatch=2、vLLM memory=0.4、eager=True、free_cache_engine=True。
训练总批量16、group=8、PPO minibatch=64、学习率、路由及辅助损失系数均保留。
更新共享代码后，训练机执行 `bash examples/webshop_comparison/retrain_esopd_serial.sh`：
三个规模先各跑一完整步，全部通过后，再从基础权重分别串行训练150步；使用全新目录。
CPU配置/梯度核验不能替代H100烟测，详见[故障与验证记录](../../analysis/webshop_esopd_oom_fix_20261025.md)。
**同日后续修复：** 撤销与 vLLM0.8.2 显存池冲突的 `expandable_segments:True`，
串行脚本和实际训练子进程均清除 PyTorch allocator 环境变量，保留 microbatch=1 配置。

**2026-10-18最新入口：** 使用[4B补五方法、8B最新catalog1k七方法命令](../../analysis/webshop_4b_8b_remaining_commands_20261018.md)，对应 `run_remaining.sh`。4B追加到已完成GRPO/SDAR的匹配索引目录；8B新建目录并带独立输出头同步兼容修复。下文 `run_4b.sh` / `run_8b.sh` 保留的是历史旧配方，不用于当前主表。

在训练机 `/gemini/space/sqs1/AgentRLOPD` 内运行；两个模型各有独立入口。
每个入口依次执行 GRPO、GiGPO、RLSD、SDAR、StepOPSD、AgentOPSD、ESOPD。
**每个方法独占全部 8 张 GPU**；两个入口需要分别放在两个 8 卡任务中，
或在同一个分配上先后执行。任一方法失败即停止，已经完成的方法自动跳过。

只在开发机更新代码，并在共享目录写入版本号：

```bash
cd /gemini/space/sqs1/AgentRLOPD
git pull --ff-only origin master
git rev-parse HEAD > .webshop_code_revision
```

训练任务仅运行以下命令，不执行 Git：

```bash
cd /gemini/space/sqs1/AgentRLOPD

# 平台任务 A：4B，七种方法顺序运行
bash examples/webshop_comparison/run_4b.sh --catalog 1k --steps 150

# 平台任务 B：8B，七种方法顺序运行
bash examples/webshop_comparison/run_8b.sh --catalog 1k --steps 150
```

也可一方法一平台任务；每个任务仍需要 8 卡：

```bash
bash examples/webshop_comparison/run_4b.sh --methods grpo
bash examples/webshop_comparison/run_4b.sh --methods gigpo
bash examples/webshop_comparison/run_4b.sh --methods rlsd
bash examples/webshop_comparison/run_4b.sh --methods sdar
bash examples/webshop_comparison/run_4b.sh --methods stepopsd
bash examples/webshop_comparison/run_4b.sh --methods agentopsd
bash examples/webshop_comparison/run_4b.sh --methods esopd

bash examples/webshop_comparison/run_8b.sh --methods grpo
bash examples/webshop_comparison/run_8b.sh --methods gigpo
bash examples/webshop_comparison/run_8b.sh --methods rlsd
bash examples/webshop_comparison/run_8b.sh --methods sdar
bash examples/webshop_comparison/run_8b.sh --methods stepopsd
bash examples/webshop_comparison/run_8b.sh --methods agentopsd
bash examples/webshop_comparison/run_8b.sh --methods esopd
```

## 环境与数据

- 默认激活 `/root/miniconda3` 中的 `verl-webshop`；若你的可用环境是
  `verl-agent-webshop`，在命令前加 `WEBSHOP_CONDA_ENV=verl-agent-webshop`。
- 模型默认位于 `/gemini/space/sqs1/models/Qwen3-4B`、`Qwen3-8B`。
  可以通过 `MODELS_ROOT` 指定父目录。
- 默认 `--catalog 1k`，继承 SDAR 公开 WebShop 脚本的 `use_small=True`：
  `agent_system/environments/env_package/webshop/webshop/data/items_shuffle_1000.json`、
  `items_ins_v2_1000.json`。原环境也读取 `items_human_ins.json`，即使 human_goals=False。
  **1000 商品是环境规模，150 次更新是完整训练预算；这不是单步 smoke。**
- `--catalog all` 明确选择百万商品库 `items_shuffle.json` / `items_ins_v2.json`。
  这与公开脚本默认值不同，应独立标注实验规模，不能与 1k 结果混为一组。
  前版七方法启动器强制 False，是错误地将完整训练等同于百万商品；本次纠正。
  旧回退只撤销 worker 改造，没有纠正这一参数，故没有解决截图中的主机 OOM。
- 保持作者环境 `num_products=None`，两种商品 JSON 配置均使用
  `webshop/search_engine/indexes/`；不自动切换为 `indexes_1k`，不修改搜索/奖励语义。
  这意味着需保留已有完整 Lucene 索引，即使商品 JSON 为 1k。
  SDAR 的 `setup.sh -d all` 会下载两种商品 JSON 并建立索引；下载 all 不等于运行 use_small=False。
  不需要 Search-QA 的 FAISS 服务，也不需要单独部署 WebShop HTTP/浏览器服务。
- 依赖按 SDAR 的 WebShop 专用安装：Python 3.10、torch 2.6.0+cu124、
  vLLM 0.8.2、flash-attn 2.7.4.post1、OpenJDK 11、兼容的 Pyserini/PyJNIus、
  spaCy `en_core_web_sm`。已有服务器环境已报告 Java/Lucene 查询成功，不要因此升级整个环境。
  启动器检查 8 卡、本地权重、选定商品文件、human 指令文件、spaCy 和真实 Lucene 查询。
- 仍使用恢复后的原 `WebshopWorker` / `WebshopMultiProcessEnv`、商品/目标构造及采样。
  不使用共享 catalog、环境池或紧凑目标模板；不提供 CPU pool smoke 入口。
  完整预算保持 16×8 个训练 worker + 128 个验证 worker。
- 旧对话“sqs-给出SDAR复现命令”验证了 1k 的单步 GPU 链路和百万商品基本交互。
  这不能当作 Qwen3-4B/8B 七方法完整预算都已经训练成功的证据。

推荐分配（工程预留，非作者公布的最低硬件，也不是本机 GPU 实测）：

| 独立任务 | GPU | CPU | 主机内存 | 可用磁盘 |
| --- | --- | --- | --- | --- |
| Qwen3-4B，1k，七方法顺序 | 8×H100 80GB | 64–128 vCPU | 512GB | ≥1TB |
| Qwen3-8B，1k，七方法顺序 | 8×H100 80GB | 128 vCPU | 建议 768GB–1TB，512GB 未验证 | ≥2TB |

磁盘预留考虑七个方法分别留最近两份模型+优化器 checkpoint 和保存时临时峰值。
百万商品+原 256 独立 worker 已在 512GB 初始化失败，不能承诺仅加到 1TB 就够。
应测量该配置单 worker 的稳态/初始化峰值，再估算所有 worker、Ray object store
和模型/优化器的主机内存总和；本轮不为百万配置编造保证运行的资源数字。
环境初始化仍先用 CPU，正常加载模型后 GPU 才有显存；不应再持续出现百万进度和
`Loaded 11674685 goals`。精确启动时间取决于并发、文件系统及节点负载，无固定承诺。

官方依据：
[SDAR 默认环境配置](https://github.com/ZJU-REAL/SDAR/blob/master/verl/trainer/config/ppo_trainer.yaml)、
[SDAR WebShop 脚本](https://github.com/ZJU-REAL/SDAR/blob/master/examples/sdar_trainer/run_webshop_3b.sh)、
[SDAR 安装说明](https://github.com/ZJU-REAL/SDAR#install-supported-environments)、
[WebShop 数据规模说明](https://github.com/princeton-nlp/WebShop#installation)。

- Java 路径按真实 `libjvm.so` 定位：保留有效的 `JAVA_HOME`/`JVM_PATH`，
  或解析 `java` 的软链接、Conda 的 `lib/jvm`、`java.home` 和系统 JDK。
  不再仅凭 `$CONDA_PREFIX/bin/java` 存在就把 `$CONDA_PREFIX` 当作 Java 根目录。
  选中的两个变量会显式写进 `launch.sh`，并传给 Ray worker。
- 不停止已有 Ray 作业、不杀其他训练进程，不设置示例中的内部代理或 WandB 密钥。

## 训练配置及来源

| 方法 | 参数来源 | 关键算法参数 |
| --- | --- | --- |
| GRPO | `examples/grpo_trainer/run_webshop_qwen3_1b.sh` | KL loss 开启，系数 0.01 |
| GiGPO | `examples/gigpo_trainer/run_webshop_qwen3.sh` | `mean_norm`，gamma=0.95，step weight=1.0，KL loss 关闭 |
| RLSD | `examples/rlsd_trainer/run_webshop_qwen3.sh` | lambda=0.5，warmdown=100，clip=0.2 |
| SDAR | `examples/sdar_trainer/run_webshop_qwen3.sh` | coef=0.01，gate_beta=5.0 |
| StepOPSD | SDAR 的 WebShop 环境/优化器模板 + 本仓库 StepOPSD 实现 | mix_lambda=0.2，warmdown=50，clip=0.2，stale refresh=10 |
| AgentOPSD | `examples/agentopsd_trainer/run_webshop_3b.sh` | v0=0.5，mult_lambda=0.5，**token** 粒度，belief_mult/signed 开启 |
| ESOPD | `examples/es_opd/run.sh` 对应的 `es_opd.launch` | `fkl_route_v2`，四分区 Route，固定 coef=0.001，weight_sum 归一化 |

AgentOPSD WebShop 脚本直接复制自作者仓库
[ZethWang/AgentOPSD](https://github.com/ZethWang/AgentOPSD/blob/0c478b2d7cdc201d9b1f076ec5b3dec7e88a161b/examples/agentopsd_trainer/run_webshop_3b.sh)，
commit `0c478b2d7cdc201d9b1f076ec5b3dec7e88a161b`，保留原文件内容，Apache-2.0。
它与 ALFWorld 的 turn 粒度不同。RLSD 来源是本仓库 SDAR examples 中的 RLSD baseline。
StepOPSD 是论文复现，WebShop clean-step 是本仓库扩展，不是作者官方 WebShop 实验。

这是针对本地 Qwen3 的 **examples 适配实验**：运行时读取 examples 的 trainer 参数，
仅调整模型/数据/输出路径、资源、共同预算和记录方式，生成实际执行的 Bash 脚本。
不是原论文超参数和模型完全一致的复现。ESOPD 采用现有 Route，不加入 ALFWorld
因果先导实验的熵奖励，也不使用仍待验证的 8B stable 变体。

共同协议：non-think（`enable_thinking=false`）；16 tasks × 8 rollouts；
每回合最多 15 步；prompt/response 最大 4096/512；学习率 1e-6；
PPO minibatch=64；150 次更新；每 5 步验证 128 个任务，保留示例的温度 0.4
采样验证；每 10 步保存完整训练状态，只保留最近 2 个 actor checkpoint。
WebShop 验证从前 500 个目标中抽样，并不是 ALFWorld 的固定 panel，
这里的 128 任务结果也不等价于完整 500 目标测试。

资源适配：8 卡 FSDP、rollout TP=2；4B/8B actor microbatch=4/1，
log-prob microbatch=8/4，vLLM memory utilization=0.50/0.45；eager/cache release 开启；
FlashAttention 后端，避开此前 XFormers paged-KV 的报错路径；checkpoint 串行写入。
原例的算法、KL、熵奖励和优化器设置均按方法保留；ESOPD 使用自身 launcher 的设置，
另显式启用共享 student forward 和全局 policy token mean。这些调整不代表已验证
WebShop 的训练坍塌被修复。

## 查看命令、续训与产物

本机 CPU 也可检查所有最终配置，不会创建训练目录：

```bash
python -m benchmark.webshop_matrix --model 4b --dry-run
python -m benchmark.webshop_matrix --model 8b --dry-run
```

默认输出目录是 `checkpoints/webshop_comparison_1k/<method>_webshop_<size>_s0_full_script/`；
`--catalog all` 默认写入 `checkpoints/webshop_comparison_all/`，显式 `--output-root` 优先。
历史目录名 `full_script` 表示完整预算，并不表示百万商品。
其中保存 `launch.sh`、`launch.json`、`resolved.yaml`、`train.log` 和训练 checkpoint；
ESOPD 另保存 `es_opd_resolved.yaml`、`iteration_metrics.jsonl` 等原有诊断产物。
`launch.json` 记录商品规模/数据文件/索引、源 example、其 SHA256 和开发机提供的 Git commit。
续训或跳过完成任务前均检查最终配置一致性，禁止把 1k 与百万商品结果互相复用。
启动器只读取 `.webshop_code_revision`（或 `WEBSHOP_CODE_REVISION` 环境变量），
不会执行 Git；版本号未提供时该字段为 null，不阻断训练。
版本号用于记录开发机同步的提交，源 example 的 SHA256 记录实际读取的脚本内容。
日志和结果的 Git 提交、推送也只在开发机操作。

失败后先修复实际报错，再通过匹配的完整 checkpoint 续训：

```bash
bash examples/webshop_comparison/run_8b.sh --methods stepopsd --resume
```

续训检查原配置及所有 8 个 rank 的模型、优化器、extra_state 和数据状态；
文件齐全是必要条件，但不能替代反序列化验证。失败保存导致的损坏 checkpoint
需要先检查、回退到完整 checkpoint，不能强行直接续训。
默认不覆盖已有失败目录。重新开始使用新输出根目录：

```bash
bash examples/webshop_comparison/run_8b.sh --output-root checkpoints/webshop_comparison_rerun
```

新增脚本仅在本机验证配置解析、Bash 执行及参数传递；完整 GPU 训练需要在服务器执行。

如果遇到 `Unable to find libjvm.so`，先更新代码后重新运行原命令。
这是 JVM 定位问题，通常尚未开始训练，不是 Gym 警告或模型训练坍塌。
也可在激活 WebShop 环境后独立检查：

```bash
python -m benchmark.webshop_java
```

该检查打印实际 `JAVA_HOME` 和 `JVM_PATH`，不会安装/升级 Java 或 Python 依赖。
若找不到已有 JVM，可显式提供现有安装的两个真实绝对路径再启动。

若仍失败，先收集实际环境报告，而不是直接重装依赖：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${WEBSHOP_CONDA_ENV:-verl-webshop}"
export _JAVA_OPTIONS="${_JAVA_OPTIONS:--XX:+UseSerialGC -Xss512k -Xmx1g}"
python -u -m benchmark.diagnose_webshop
```

报告默认写入 `analysis/webshop_environment.txt`。检查现有 Conda 环境、Java 真实路径、
Pyserini/PyJNIus 版本；每个找到的 JVM 用独立进程测试动态库加载、JNI、Lucene
以及当前仓库和旧 `/gemini/space/sqs1/SDAR` 的完整商品索引。记录完整异常，
不启动训练/Ray，不安装包，不加载完整商品 JSON，也不改动环境或索引。
每个子进程最多运行 60 秒；诊断脚本完成不代表所有检查通过，应查看各项结果。
若 Java 在其他自定义目录，可加 `--jvm /真实路径/libjvm.so`。
需在实际训练容器中再次运行报告，开发容器的安装情况不能证明训练容器配置正确。
