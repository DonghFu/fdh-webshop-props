# ScienceWorld：手动配置镜像、统一数据目录、运行GRPO/SDAR

2026-10-24新增：4B ESOPD等待偏置核验及训练集留出筛选重训入口，见[重训说明与完整命令](../../analysis/scienceworld_esopd_review_20261024/retraining.md)。该配方是待验证候选，不宣称已改善分数；默认七方法旧配方数值不变。

2026-10-18扩展：七方法×1.7B/4B/8B的150步命令及在原目录跳过已完成GRPO的用法，见[七方法追加训练](../../analysis/scienceworld_all_methods_commands_20261018.md)。原GRPO/SDAR默认100步及生成命令保持不变；额外方法是本框架的ScienceWorld适配。

2026-10-23修复：StepOPSD在warmdown结束后跳过无效的教师前向与动作解析；`--append --resume`可在原目录恢复带`failed.json`的StepOPSD，检查原配置以及完整模型/优化器/RNG/数据加载器文件，保留原日志与启动配置。其他方法的辅助状态尚未审计恢复；无失败标记的未完成目录仍拒绝恢复，以免覆盖其他训练机上仍在运行的实验。详见[8B故障与恢复说明](../../analysis/scienceworld_8b_recovery_20261023.md)。

本次重新对照[论文2610.19789](https://arxiv.org/pdf/2610.19789)附录C、表S2–S4及[官方代码35a44f5](https://github.com/aim-uofa/Self-Distillation-AgentRL/tree/35a44f5c5647b1785ad23ddf0ffbd196b695bf86)。已将正式训练默认步数从150修正为论文的100；其余数据/奖励/SDAR核心配置匹配。我们使用现有Qwen3-4B/8B及8×H100，是模型与执行配置适配，不能称为Qwen3.5-2B/4B/9B原实验的完全复现。

环境由用户手动配置后保存成镜像。数据放共享盘，训练脚本只激活环境与读取数据，不创建Conda环境、不装包、不重新下载数据。旧自动环境安装入口setup_dev.sh已移除；已建好的旧环境无需删除，SCIENCEWORLD_CONDA_ENV仍可指定其绝对前缀。

## 一、镜像中的Conda环境：只手动配置一次

以当前已经跑通Search/ALFWorld、内含verl-agent的Linux x86_64镜像为基础。此处不是在空白镜像上重装整个CUDA训练栈；也不要把参考仓库的Qwen3.5版全量requirements装进现有Qwen3项目。

首次创建新环境（若已创建verl-scienceworld，跳过conda create）：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda create -y -n verl-scienceworld --clone verl-agent
conda activate verl-scienceworld

conda install -y --freeze-installed -c conda-forge openjdk=11
python -m pip install --no-deps scienceworld==1.2.3 py4j==0.10.9.9

# 重新激活，使Java的Conda激活钩子生效
conda deactivate
conda activate verl-scienceworld
java -version

python - <<'PY'
from importlib.metadata import version
for name in ('torch', 'vllm', 'transformers', 'ray', 'numpy', 'pyarrow', 'scienceworld', 'py4j'):
    print(f'{name}=={version(name)}')
PY

python -m pip freeze > "$CONDA_PREFIX/scienceworld-image-requirements.txt"
conda list --explicit > "$CONDA_PREFIX/scienceworld-image-conda-explicit.txt"
```

当前已回传并跑通的基础训练环境为Torch2.8.0、vLLM0.11.0、Transformers4.57.3；克隆保留它们。ScienceWorld包自带JAR，只依赖Py4J；--no-deps避免重解训练栈依赖。OpenJDK11安装只发生在新环境中。不要在现有verl-agent或verl-webshop直接升级依赖。

将配置好的环境保存进你的平台镜像。之后各训练容器使用该镜像并激活`verl-scienceworld`即可；不再创建环境。环境默认位于镜像内`/root/miniconda3/envs/verl-scienceworld`，不要求它在共享盘。激活辅助脚本会识别Conda Java的`lib/jvm`及`bin`布局。

若希望离线安装两个包，将离线包wheels目录上传后，把pip安装那一行换成：

```bash
python -m pip install --no-deps --no-index \
  --find-links /gemini/space/sqs1/bootstrap/scienceworld_bundle/wheels \
  scienceworld==1.2.3 py4j==0.10.9.9
```

离线小包不含Linux Java或完整训练栈；Java与基础镜像仍需提前准备。

## 二、开发机更新代码，数据统一存到共享盘

```bash
cd /gemini/space/sqs1/AgentRLOPD
git -c safe.directory="$PWD" pull --ff-only origin master
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl-scienceworld

export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models
export HF_ENDPOINT=https://hf-mirror.com
```

**推荐：从Git随附的已校验原件离线准备。两个JSON共100,176字节，服务器无需访问HF或镜像：**

```bash
mkdir -p "$SCIENCEWORLD_DATA_ROOT/scienceworld_agentgym/source"
cp -n examples/scienceworld_comparison/source/sciworld_train.json \
  examples/scienceworld_comparison/source/sciworld_test.json \
  "$SCIENCEWORLD_DATA_ROOT/scienceworld_agentgym/source/"
```

然后直接执行第三部分的预处理、模拟器预检命令。原件逐字节匹配固定revision的SHA，预处理会再次校验。已有正确数据不覆盖。

如果选择从HF/镜像下载，下面命令只下载原始名单并验证SHA，不做预处理：

```bash
python -u -m benchmark.scienceworld_data \
  --data-root "$SCIENCEWORLD_DATA_ROOT" --download-only
```

这一步是纯stdlib下载/校验，不需要GPU、PyArrow或模拟器。下载器支持HF_ENDPOINT，上述命令使用hf-mirror.com；不设置时使用huggingface.co。切换镜像不改变固定revision或SHA，错误内容不会写入数据文件。固定来源：

- 数据仓库：`AgentGym/AgentGym-RL-Data-ID`
- revision：`99d0b7923bf126d9c6cdea5f362d2d41ccb5d493`
- [train/sciworld_train.json](https://huggingface.co/datasets/AgentGym/AgentGym-RL-Data-ID/resolve/99d0b7923bf126d9c6cdea5f362d2d41ccb5d493/train/sciworld_train.json)
- [eval/sciworld_test.json](https://huggingface.co/datasets/AgentGym/AgentGym-RL-Data-ID/resolve/99d0b7923bf126d9c6cdea5f362d2d41ccb5d493/eval/sciworld_test.json)

保存到：

```
/gemini/space/sqs1/datasets/scienceworld_agentgym/source/sciworld_train.json
/gemini/space/sqs1/datasets/scienceworld_agentgym/source/sciworld_test.json
```

已有正确文件直接复用；SHA不匹配则拒绝覆盖。无需额外下载Wikipedia、商品库、图像或启动检索服务。ScienceWorld的状态由Python包自带的Java模拟器生成。

## 三、单独预处理数据，再检查模拟器

```bash
python -u -m benchmark.scienceworld_data --data-root "$SCIENCEWORLD_DATA_ROOT"

python -u -m benchmark.scienceworld_probe \
  --data-root "$SCIENCEWORLD_DATA_ROOT" \
  --output analysis/scienceworld_preflight.json
```

后两步不访问网络、不占GPU。预检真实启动Java，检查ScienceWorld版本、23个保留任务家族的映射/variation数量，并在五个评估类别各重置一题、执行一次look around。

| 文件 | 数量 | 用途 |
|---|---:|---|
| source/sciworld_train.json | 2120 | 原始训练ID，固定SHA |
| source/sciworld_test.json | 200 | 原始评估ID，固定SHA |
| train.parquet | 2120 | 保留原始训练名单备查，不用于训练 |
| train_disjoint.parquet | 2059 | 排除全部评估ID中的61条重叠，实际训练 |
| test.parquet | 200 | 正式验证/最终评估的固定任务 |
| test_first_8.parquet | 8 | 只有短烟测创建，不作为正式结果 |

所有parquet及manifest都在`/gemini/space/sqs1/datasets/scienceworld_agentgym/`。生成采用文件锁与原子写入；已有文件先校验身份和SHA，不覆盖不明来源文件。短烟测依然排除完整200题的重叠，不仅排除前8题。

评估类别：Measure53、Test-Conductivity83、Find44、Chemistry-Mix5、Lifespan15。任务ID通过固定目录顺序映射，不能按任务名重新排序或改用模拟器内置train/test划分。关闭easy/teleport简化。固定ScienceWorld1.2.3；官方说明1.3.0会改变枚举顺序、部分物理轨迹/歧义解析，不能随意升级替代本协议。

## 四、两个8×H100训练容器：先各运行一次短烟测

两个容器都选择上面保存的镜像，挂载相同的代码、数据和模型目录。

机器A，4B：

```bash
cd /gemini/space/sqs1/AgentRLOPD
export SCIENCEWORLD_CONDA_ENV=verl-scienceworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/scienceworld_comparison/run_4b.sh --stage smoke
```

机器B，8B：

```bash
cd /gemini/space/sqs1/AgentRLOPD
export SCIENCEWORLD_CONDA_ENV=verl-scienceworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/scienceworld_comparison/run_8b.sh --stage smoke
```

各自顺序执行GRPO、SDAR各1步，验证前8题。SDAR独立从同一个基础模型初始化，不接着GRPO权重训练。脚本只在空闲8×H100分配上运行；不停止其他实验、不删除旧结果。需要CPU主机内存和进程数支持并行JVM：完整配置最多128个训练worker加32个验证worker，各heap上限512MB。

模型目录为：

```
/gemini/space/sqs1/models/Qwen3-4B
/gemini/space/sqs1/models/Qwen3-8B
```

## 五、短烟测通过后，正式100步

4B机器：

```bash
cd /gemini/space/sqs1/AgentRLOPD
export SCIENCEWORLD_CONDA_ENV=verl-scienceworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/scienceworld_comparison/run_4b.sh --steps 100
```

8B机器：

```bash
cd /gemini/space/sqs1/AgentRLOPD
export SCIENCEWORLD_CONDA_ENV=verl-scienceworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models
bash examples/scienceworld_comparison/run_8b.sh --steps 100
```

每条命令分别顺序跑GRPO→SDAR，各100个global step。可加`--methods grpo`或`--methods sdar`只跑一个。需要延长预算时可显式改--steps，但不再把150步称为论文配置。输出到全新`checkpoints/scienceworld_模型_full_时间_PID/{grpo,sdar}`，含train.log、resolved.yaml、launch.sh、launch.json及完成/失败标记。

只检查配置不启动模型时：

```bash
source examples/scienceworld_comparison/activate.sh
python -m benchmark.scienceworld_matrix --model 4b --dry-run
python -m benchmark.scienceworld_matrix --model 8b --dry-run
```

## 六、论文、源码与本次适配的边界

| 参数 | 本次 | 与论文关系 |
|---|---|---|
| 数据 | 2059训练/200评估，固定任务ID | 匹配附录C.1 |
| 训练预算 | 100步；初始及每5步验证 | 修正后匹配表S2 |
| task batch / rollout | 16 / 8 | 匹配表S2/S3 |
| PPO mini / micro | 64 / 每GPU1个turn | 匹配；rollout.n=1，env.rollout.n=8，不重复乘8 |
| actor/ref logprob micro | 每GPU1个turn | 匹配 |
| 学习率 / warmup / weight decay | 1e-6 / 0 / 0.01 | 匹配 |
| PPO clipping / grad cap | 0.2、0.2、dual3 / 1.0 | 匹配 |
| KL / entropy | 0.01 / 0.001 | 匹配 |
| prompt / response / history / horizon | 4096 / 512 / 2 / 20 | 匹配 |
| 训练采样 | T1、top-p1、top-k不限 | 匹配 |
| 训练episode reward | 最终native score / 100，保留负数 | 匹配；复制到每个turn，再按无效动作减0.1 |
| SDAR辅助系数 / gate | 0.01 / beta5，gate与teacher均detach | 匹配算法S4 |
| 教师技能 | general+当前类别skill，仅训练teacher可见 | 匹配固定参考技能库 |
| 单次验证 | 完整200题，batch32，T0.4采样 | 匹配；最后8题保留 |
| 精度 | actor权重FP32、BF16计算、FP32归约；ref/rollout BF16 | 匹配；新增显式dtype防默认漂移 |
| 模型 / GPU | Qwen3-4B/8B、H100 | 适配；论文为Qwen3.5-2B/4B/9B、H800 |
| vLLM | TP2、eager、chunked prefill关闭、显存0.4 | 兼容当前Qwen3栈；论文TP1、CUDA graphs、chunked+GDN |
| 最终论文表格 | 当前训练入口尚未执行8种子独立评估 | 单次日志不能当论文均值±标准差 |

逐任务最终分数均值为`val/scienceworld/overall/score`，允许负值，不是成功率。score>=100才算满分成功，score>0仅表示取得部分得分。按traj_uid取最后一个有效turn，再跨全部batch按任务平均，不按turn或batch均值简单平均。五类别按各自题数计入Overall，不对五类别简单平均。

论文最终结果是八个rollout seed（0–7）、T0.4的独立评估均值和样本标准差，按task和turn定义采样种子。现有训练脚本仅提供训练及训练中验证；尚未接入该论文的完整最终八种子评估器。不能仅将env.seed改八次就声称复现其固定task/turn采样规则。

## 七、回传预检

```bash
cd /gemini/space/sqs1/AgentRLOPD
result=analysis/scienceworld_preflight.json
git -c safe.directory="$PWD" add -- "$result"
git -c safe.directory="$PWD" commit --only -m "Return ScienceWorld server preflight" -- "$result"
git -c safe.directory="$PWD" push origin master
```

保留数据和权重在共享盘，不提交Git。下载受限时可手动上传已提供的离线小包；其中数据与本次协议兼容，镜像环境仍按手动命令准备。

## 验证范围

本地已下载并校验两个固定原始ID文件，生成2059/200划分；Java11+ScienceWorld1.2.3实际验证任务目录并对五个类别重置/执行动作；重新解析两模型×两方法正式与短烟测配置，并检查奖励/指标/技能/8卡可见性及既有Search/ALFWorld回归。具体证据见analysis/scienceworld_paper_audit_20261015.json及对应报告。尚未在用户H100上运行ScienceWorld模型训练，不将CPU测试称为GPU训练通过。

## 八、单台8×H100串行：1.7B → 4B → 8B，仅GRPO，各150步

2026-10-16按用户要求新增Qwen3-1.7B入口。本节显式改为150步；默认100步及此前GRPO/SDAR双方法入口保持原样。其余数据、奖励、优化器、batch和评估配置不变。三个模型分别从各自基础权重开始，不相互继承，也不运行SDAR或额外的GPU烟测。

开发机先更新共享代码：

```bash
cd /gemini/space/sqs1/AgentRLOPD
git -c safe.directory="$PWD" pull --ff-only origin master
```

训练机使用已配置的ScienceWorld镜像，在一台空闲8×H100分配中执行：

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
export SCIENCEWORLD_CONDA_ENV=verl-scienceworld
export SCIENCEWORLD_DATA_ROOT=/gemini/space/sqs1/datasets
export MODELS_ROOT=/gemini/space/sqs1/models

run_stamp=$(date +%Y%m%d_%H%M%S)
output_root="checkpoints/scienceworld_grpo150_${run_stamp}"
mkdir -p analysis

for model in 1p7b 4b 8b; do
  bash examples/scienceworld_comparison/run_pair.sh "$model" \
    --stage full --methods grpo --steps 150 --seed 0 \
    --output-root "${output_root}/${model}" \
    2>&1 | tee "analysis/scienceworld_grpo150_${model}_${run_stamp}_launch.txt"
done
'
```

一项成功退出后才启动下一项；任何一项失败即停止。三个目录分别为 `输出根目录/1p7b/grpo`、`4b/grpo`、`8b/grpo`，各有train.log、resolved.yaml、launch.json、权重及完成/失败标记。不复用旧目录，不停止已有作业，不安装包或下载数据；每项仍自动执行CPU/JVM预检。1.7B/4B/8B的GRPO150步配置已通过CPU解析，12项ScienceWorld测试及Shell语法检查通过，实际H100训练由服务器执行。
