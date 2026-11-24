# AppWorld：Qwen3-1.7B / 4B / 8B × 七种方法

适配GRPO、GiGPO、RLSD、SDAR、StepOPSD、AgentOPSD、ESOPD；每种方法从相同规模的基础模型独立初始化，默认150个global step。正式比较前先完成CPU模拟器预检及服务器GPU烟测。

这是AppWorld新环境的统一协议适配，**不是七种方法在AppWorld上的已发表结果复现承诺**。本地参考仓库没有AppWorld专用的七方法训练脚本。方法实现沿用AgentRLOPD当前版本，优化器/方法参数复用已审计的ScienceWorld公共配置函数；AppWorld的任务、上下文、horizon、代码解析、技能与评估单独配置。

## 1. 固定来源与数据

- 本地参考：`verl-agent` commit `20bd331bdbc9026a5668e11362178e10ab7400c8`。[实验性接口说明](https://github.com/langfengQ/verl-agent#6-appworld-experimental)。
- 引擎：[AppWorld官方发布版0.1.3.post1](https://github.com/StonyBrookNLP/appworld/tree/66ad8099e12188ece0d3fe45e661dbc01880813b)，commit `66ad8099e12188ece0d3fe45e661dbc01880813b`。当前main是0.2开发版，本协议不混用它的数据或依赖。
- 数据：该发布版下载器使用的[官方data-0.1.0.bundle](https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle)。无需HuggingFace或Wikipedia索引。
- 文件34,280,074字节（约34.3MB），SHA256 `fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250`。
- 解包后14,696个文件、169,528,045字节；与保留的压缩包合计约204MB，文件系统占用可能更高。运行产生的数据库状态/日志另计。
- 数据树SHA256：`6b705ea19c34552b9683f86039b4a0043871205e561cd65eb8f6a220e9484a64`；只排除Python运行产生的pycache/pyc/pyo。

| 官方文件中的划分 | 实测任务数 | 本协议用途 |
|---|---:|---|
| train | 90 | RL训练，按真实task_id分组 |
| dev | 57 | 初始及每20步验证，最终步也验证；全部题目，最后不足8题的batch保留 |
| test_normal | 168 | 指定checkpoint后单独最终评估 |
| test_challenge | 417 | 指定checkpoint后单独最终评估 |

这些数量来自固定bundle的真实ID文件，不使用原来占位的geometry3k数据。四个集合互不重叠。下载先写临时目录、校验SHA、解包验证，再原子发布；已有数据先核验，不调用上游会删除既有data目录的下载命令。原始bundle、解包数据、parquet、任务指令、参考解和运行数据库均不提交Git。

2026-10-21起，AppWorld正式训练默认验证间隔从5改为20，烟测仍在第1步验证。150步正式训练在0、20、40、60、80、100、120、140、150步验证，共9次；保存仍每10步一次。这个改动减少验证开销，不提高单个训练阶段的显存预算或计算并发。已启动进程继续使用启动时配置；旧5步配方与新20步配方的最佳验证分数应标注不同评估频率。旧目录与新配置不匹配时，`--append`仍会拒绝覆盖；新配方使用新批次目录。

2026-10-22修复：官方0.1.3.post1的API日志无法保存含Python `Ellipsis` 的参数，导致`/execute` HTTP500。服务器现通过仓库内入口加载日志序列化兼容层，实际API参数、数据库及官方评估器保持原样；正常调用日志的JSON字节不变，只有Ellipsis在日志中记录为显式类型标记。兼容层ID/SHA写入`servers/runtime.json`，无需重装镜像或修改site-packages。StepOPSD同时修复BPE标签边界匹配；真正没有完整代码的批次保留GRPO优势，记录`step_opsd/empty_action_batch=1`，不扩大到推理或环境观测token。详见[故障修复记录](../../analysis/appworld_failure_fix_20261022.md)。已经启动的服务/训练进程不会自动加载补丁。

## 2. 开发机：拉代码并手动配置镜像环境

以已经跑通Search/ALFWorld的镜像为基础，保留其`verl-agent` GPU环境。**AppWorld单独使用CPU环境`appworld`**，因为旧发布版依赖Pydantic1/SQLModel0.0.10，不能直接装进当前GPU栈。训练侧改为stdlib HTTP客户端，无需安装AppWorld。

开发机执行；创建CPU环境只需一次，已存在则跳过create：

```bash
cd /gemini/space/sqs1/AgentRLOPD
git -c safe.directory="$PWD" pull --ff-only origin master
source /root/miniconda3/etc/profile.d/conda.sh
conda create -y -n appworld python=3.12
conda activate appworld

python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -r examples/appworld_comparison/server-requirements.txt \
  -c examples/appworld_comparison/server-constraints.txt
appworld install
python -m pip check
python -m pip freeze > "$CONDA_PREFIX/appworld-image-requirements.txt"
conda list --explicit > "$CONDA_PREFIX/appworld-image-conda-explicit.txt"
```

镜像中同时保存原来的`verl-agent`和新建的`appworld`环境。CPU运行时的固定版本已经过本机真实模拟器测试；Linux可能额外安装平台依赖，服务器预检会记录实际版本和引擎文件SHA。PyPI镜像某个版本缺失时可将`-i`换成`https://pypi.org/simple`，不去掉版本约束。不要在CPU环境里`pip install -e .`，以免安装GPU训练依赖；也不要在GPU环境装`appworld`。

这不是空白镜像的一键CUDA安装器。现有已回传GPU环境使用Torch2.8.0、vLLM0.11.0、Transformers4.57.3；沿用已经跑通的镜像及其依赖。训练启动不会安装包、下载数据或创建Conda环境。

## 3. 开发机：统一下载、预处理、CPU预检

```bash
cd /gemini/space/sqs1/AgentRLOPD
export APPWORLD_CONDA_ENV=verl-agent
export APPWORLD_ROOT=/gemini/space/sqs1/datasets/appworld
export APPWORLD_SERVER_PYTHON=/root/miniconda3/envs/appworld/bin/python
export MODELS_ROOT=/gemini/space/sqs1/models

bash examples/appworld_comparison/prepare_dev.sh
```

该命令顺序执行：CPU环境下载/解包固定bundle → GPU环境中的PyArrow离线生成真实ID parquet → CPU环境启动两个本地官方HTTP服务，验证状态隔离、终局奖励、结束吸收、无效代码不执行，再用官方两条train参考解验证模拟器。参考解仅用于这项独立软件测试，不进入训练提示或技能。

CPU预检输出`analysis/appworld_server_preflight.json`。成功后将**包含两个环境的镜像**保存，训练机选择该镜像并挂载同一代码、数据、模型目录。

共享盘布局：

```text
/gemini/space/sqs1/datasets/appworld/
  downloads/data-0.1.0.bundle
  data/{datasets,tasks,base_dbs,api_docs,...}
  source_manifest.json
  prepared/{train,dev,dev_smoke,test_normal,test_challenge}.parquet
  prepared/*.manifest.json
  experiments/outputs/模型批次/方法/worker_*/episode_*/...
```

S3连接受限时，将本机准备好的原始bundle上传任意位置，例如`/gemini/space/sqs1/datasets/appworld/downloads/data-0.1.0.bundle`，再执行：

```bash
bash examples/appworld_comparison/prepare_dev.sh \
  --bundle /gemini/space/sqs1/datasets/appworld/downloads/data-0.1.0.bundle
```

离线模式仍检查相同字节数与SHA。无需换HF镜像。若希望把每一步分开操作：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate appworld
export APPWORLD_ROOT=/gemini/space/sqs1/datasets/appworld
python -u -m benchmark.appworld_data --root "$APPWORLD_ROOT" --download
conda activate verl-agent
python -u -m benchmark.appworld_data --root "$APPWORLD_ROOT"
/root/miniconda3/envs/appworld/bin/python -u -m benchmark.appworld_probe \
  --root "$APPWORLD_ROOT" --server-python /root/miniconda3/envs/appworld/bin/python \
  --verify-solutions --output analysis/appworld_server_preflight.json
```

## 4. 三个规模各自的8×H100训练命令

每个命令在一台空闲8×H100训练分配执行。每条先顺序跑七方法各1步GPU烟测，全部通过后再顺序跑七方法各150步；烟测与正式训练使用不同新目录、独立基础权重。

1.7B：

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export APPWORLD_CONDA_ENV=verl-agent
export APPWORLD_ROOT=/gemini/space/sqs1/datasets/appworld
export APPWORLD_SERVER_PYTHON=/root/miniconda3/envs/appworld/bin/python
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/appworld_comparison/run_1p7b.sh --stage smoke
bash examples/appworld_comparison/run_1p7b.sh --steps 150
'
```

4B：

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export APPWORLD_CONDA_ENV=verl-agent
export APPWORLD_ROOT=/gemini/space/sqs1/datasets/appworld
export APPWORLD_SERVER_PYTHON=/root/miniconda3/envs/appworld/bin/python
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/appworld_comparison/run_4b.sh --stage smoke
bash examples/appworld_comparison/run_4b.sh --steps 150
'
```

8B：

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export APPWORLD_CONDA_ENV=verl-agent
export APPWORLD_ROOT=/gemini/space/sqs1/datasets/appworld
export APPWORLD_SERVER_PYTHON=/root/miniconda3/envs/appworld/bin/python
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/appworld_comparison/run_8b.sh --stage smoke
bash examples/appworld_comparison/run_8b.sh --steps 150
'
```

默认方法顺序：GRPO → GiGPO → RLSD → SDAR → StepOPSD → AgentOPSD → ESOPD。可以加`--methods grpo sdar`先验证两种，或显式传七方法。任何一项失败即停止后续项。只有两台训练机时，可以在机器A顺序执行1.7B、4B，机器B执行8B；不要在同一8卡分配里同时启动两个规模。

输出默认`checkpoints/appworld_规模_full_时间_PID/方法/`，含train.log、resolved.yaml、launch.json/sh、preflight、servers/runtime.json、权重、completed/failed标记。训练输出逐行flush，启用`Training Progress xx/150`和验证batch进度。CPU服务由launcher按需启动并只清理自己创建的进程；不使用原先的全局kill脚本。

端口默认`--base-port 0`，由操作系统分配空闲端口。launcher先建立真实监听socket，再把fd交给uvicorn，不再“试绑后关闭再绑定”。指定正数起始端口时，已占用端口自动换为空闲端口；实际地址写入各方法的`servers/pool.json`。退出时清理本次创建的独立进程组，防止后代继续持有监听fd。

正式配置136个CPU服务（16×8训练世界＋8验证世界），烟测72个（8×8＋8）。每个同时存在的世界占独立进程，训练容器须有足够CPU、内存和进程额度。数据存在共享盘，但服务在**当前训练容器的127.0.0.1**，不通过开发机转发端口。

### 全方法烟测：失败留档后继续其余项

2026-10-22新增统一入口，在一台空闲8×H100分配中串行运行三个规模×七方法，共21项；只运行烟测，不接着启动150步训练，也不执行Git：

```bash
bash examples/appworld_comparison/smoke_all.sh --models 1p7b 4b 8b
```

沿用本节的APPWORLD_CONDA_ENV、APPWORLD_ROOT、APPWORLD_SERVER_PYTHON、MODELS_ROOT环境变量。可以传`--models 1p7b`、`--models 4b`、`--models 8b`，在三台独立空闲训练机上分别运行七项；每台内部仍串行。默认七种方法全部测试，也支持`--methods`限定诊断范围。

新入口与正式训练遇错停止的行为分开：一项进程失败或证据不完整时，记录失败并继续下一项；Ctrl-C则停止整个烟测。每项保留完整启动日志及独立run目录，不覆盖旧实验、不重试已有失败、不停止其它作业。允许上一项退出后最多30秒释放GPU；仍被占用时记录资源错误，不强杀进程。

汇总在`analysis/appworld_smoke_suite_时间_PID/summary.json`和`summary.tsv`，运行中逐项更新JSON。所有方法完成后，只要有一项失败，总命令返回非零码。状态判断不仅依赖退出码，还要求方法/模型身份正确、Ellipsis真实HTTP预检通过、step1完成标记、全部8卡model/optim/extra_state分片与data.pt存在、更新/方法指标有限、最终覆盖8题。TGC为0可通过执行烟测，但不能作为训练有效性的证据。烟测使用64条训练episode，正式配置为128条，仍需检查正式训练峰值和长期稳定性。

单项checkpoint保留在`checkpoints/appworld_规模_smoke_appworld_smoke_suite_时间_PID/方法/`；汇总不含权重，权重不推Git。通过条件与连续失败调度测试见[烟测调度回归](../../benchmark/test_appworld_smoke_suite.py)。这些本机回归使用明确的合成分片，只验证调度与验收逻辑，不当作H100实测结果。

同目录追加方法：`--output-root 已有批次目录 --append --methods 新方法`。仅对配置、数据身份、完成标记及最终checkpoint步数均匹配的已完成方法执行跳过；未完成目录不会覆盖。追加不等同于从中断checkpoint恢复。批次内实际CPU运行时必须相同。

如果上一项已完成，下一项因端口等原因在训练开始前失败，可加`--append --retry-startup-failed --base-port 0`。只有配置匹配、有failed.json、没有train.log/完成标记/checkpoint的目录才会整体移至批次内`.startup_failures/`留档并重试。已经开始训练的目录仍拒绝覆盖，已完成方法继续跳过。

例如截图中的1.7B批次`appworld_1p7b_smoke_20261020_155243`已完成GRPO、GiGPO在服务启动时失败。开发机拉取修复后，在原8卡训练机恢复三个规模的烟测：

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export APPWORLD_CONDA_ENV=verl-agent
export APPWORLD_ROOT=/gemini/space/sqs1/datasets/appworld
export APPWORLD_SERVER_PYTHON=/root/miniconda3/envs/appworld/bin/python
export MODELS_ROOT=/gemini/space/sqs1/models
smoke_stamp=20261020_155243
mkdir -p analysis
for model in 1p7b 4b 8b; do
  bash examples/appworld_comparison/run.sh "$model" \
    --stage smoke --seed 0 --base-port 0 \
    --append --retry-startup-failed \
    --methods grpo gigpo rlsd sdar stepopsd agentopsd esopd \
    --output-root "checkpoints/appworld_${model}_smoke_${smoke_stamp}" \
    2>&1 | tee -a "analysis/appworld_${model}_smoke_${smoke_stamp}_launch.txt"
done
'
```

## 5. 参数与方法适配边界

| 公共项 | 设置 |
|---|---|
| 模型 | Qwen3-1.7B / Qwen3-4B / Qwen3-8B，非换名的其他模型 |
| GPU | 单机8×H100，TP2；actor FP32权重/BF16计算，rollout BF16 |
| task batch / group / PPO mini / micro | 16 / 8 / 64 / 每卡1 |
| 学习率 / KL / entropy | 1e-6 / 0.01 / 0.001 |
| PPO clip / grad norm | 0.2 / 1.0 |
| prompt / response / history / horizon | 8192 / 1024 / 4 / 50 |
| budget / test / save | 150步 / 初始、每20步及最终 / 每10步，保留2个checkpoint |
| train sampling / dev decoding | T1、top-p1 / greedy、n1 |
| reward | 终局官方TestTracker.success→10或0；无效格式另按公共配置减0.1 |
| 主评估 | 每task一次的TGC；全部同scenario变体都成功才计SGC |

GiGPO沿用gamma0.95及step advantage，使用task_id＋完整已执行code/result历史的严格哈希anchor、关闭近似匹配；因为相同空API输出可能对应不同REPL变量或数据库状态，不能只拿当前输出字符串判定同状态。这比上游实验接口的观察字符串分组更保守。RLSD沿用lambda0.5、warmdown100；SDAR辅助系数0.01、gate beta5；StepOPSD沿用mix0.2、warmdown50并改选`<code>`内部token；AgentOPSD使用真实episode success的组先验；ESOPD用现有fkl_route_v2、coef0.001。这些是当前项目统一比较选择，不能说是原论文的AppWorld专用最优超参。

RLSD/SDAR/AgentOPSD/ESOPD共享`skills/appworld`通用API执行提示，仅训练teacher可见，由本次适配撰写，未从test错误或隐藏参考解提取。StepOPSD沿用同任务成功peer teacher。学生使用参考仓库的公共AppWorld交互prompt；修正了其中未赋值passwords以及错误列表推导式的few-shot示例。

原来的projection会将缺标签回复的最后100字符直接当Python执行，并要求think标签。现在只执行恰好一个非空`<code>`块、保留Python大小写；无效回复不调用execute，仅消耗一个交互步。语法有效与目标完成分开判断。此处是明确的接口修复，与直接照抄旧bug有差异。

评估使用真实task_id，不随机重选；57题dev尾批保留；按traj_uid去重后每任务等权。TGC、SGC输出0–1，`val/appworld/score`是100×TGC。另提供`*_official_percent`，按官方实现先将比例舍入4位、再将百分数舍入1位；边界情况下与直接乘100再舍入有差别，已做官方函数交叉验证。SGC仅在覆盖整个指定split时输出；smoke子集不报完整SGC。原始turn平均奖励不能当TGC。训练中不使用test_normal反复选checkpoint。

## 6. 最终test评估（训练完成后）

例如4B GRPO第150步；替换输出批次路径。指定方法、模型必须与checkpoint一致：

```bash
bash examples/appworld_comparison/run_4b.sh \
  --mode eval --methods grpo --eval-split test_normal \
  --checkpoint /gemini/space/sqs1/AgentRLOPD/checkpoints/你的批次/grpo/global_step_150

bash examples/appworld_comparison/run_4b.sh \
  --mode eval --methods grpo --eval-split test_challenge \
  --checkpoint /gemini/space/sqs1/AgentRLOPD/checkpoints/你的批次/grpo/global_step_150
```

使用独立输出目录，不进行训练更新。普通控制台只输出聚合评估，不打印AppWorld任务指令、回复或task-wise ground truth报告。省略checkpoint表示评估基础模型，不能当训练后结果。多seed训练/评估须分别标明，当前默认单seed。

## 7. 回传预检与验证范围

开发机完成环境数据预检后回传：

```bash
cd /gemini/space/sqs1/AgentRLOPD
git -c safe.directory="$PWD" add -- analysis/appworld_server_preflight.json
git -c safe.directory="$PWD" commit --only -m "Return AppWorld server preflight" -- analysis/appworld_server_preflight.json
git -c safe.directory="$PWD" push origin master
```

本机已真实安装固定CPU版本、下载验证官方bundle、生成90/57/168/417任务parquet，验证双服务隔离和两个官方train参考解；配置已解析21组正式与21组smoke。单元测试覆盖分组、尾批、奖励、代码投影、StepOPSD选择和test只用于eval。证据见`analysis/appworld_local_preflight_20261019.json`。**尚未在用户8×H100执行模型训练，须先通过上面的GPU烟测。**

旧发布版HTTP请求模型的ground_truth_mode Literal注解存在拼接错误；客户端保留服务器minimal默认值而不显式传入该字段。官方评估器用断言表示目标未满足，HTTP评估必须按官方默认使用suppress_errors=True获得失败TestTracker；网络/协议错误仍直接失败，不转换成0分，也不重试已执行的API副作用。
