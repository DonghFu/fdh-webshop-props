# ESOPD环境信念路由v1：ALFWorld Qwen3-1.7B

本实现是原ESOPD的增量扩展，不是P0–P4反馈训练分支。仅新增`algorithm.es_opd.belief_route`开关；没有该字段时原路径不变。

## 保留什么

通过`benchmark.onep7_comparison.build_command('alfworld','esopd',...)`生成原1.7B配置：非thinking、token H/D和四区路由、skills自教师（max_hint_tokens384）、FKL、weight_sum归一化、KD系数0.001、原GRPO优势、LR1e-6、KL0.01、entropy0、batch16×group8、history2/horizon50、2048/512长度、8卡FSDP、rollout TP2。数据为原`data/alfworld_comparison/full`模板，实际任务由ALFWorld环境提供；正式评估是原seen128固定面板，greedy，每5步一次。保存每10步，按原配置保留最近2份actor。

新代码不替换原teacher/support/alpha/zone，不改变奖励、有效动作惩罚和policy loss分母。全量150步从基础Qwen3-1.7B重新初始化。烟测参数不作为正式训练起点。

## 只新增哪一条路径

真实即时下一观察 → Full/Null匹配回放 → 动作token上的平均log-prob差e → episode内log-odds信念递推 → F修正幅度 → 小幅乘原token权重。

测量视图使用384-token skills槽和256-token观察槽，真实原始prefix/response IDs保留。两个视图长度/位置匹配，只观察槽不同；下一观察不进入学生生成prompt或原KD教师。只使用当前动作之后的紧邻原始anchor，不输入reset ground truth、终局标签和未来动作。

`c_k = gamma*c_(k-1) + e_k/scale`；`B_minus = sigmoid(logit(prior)+gamma*c_(k-1))`；`B_plus = sigmoid(logit(prior)+c_k)`；`F = B_plus-B_minus`。

默认prior0.5、gamma1、scale1 nat/token。scale是显式固定证据温度，**不是已经验证的贝叶斯似然校准或成功概率**；没有复用旧4B校准。信念每个episode重新开始，不跨不同episode或训练更新累积；同一episode内按实际turn排序。未知F冻结状态，倍率回到1。只认精确token对齐，无法验证的动作不猜测跨度。重复或相关观察可能累积冗余证据，目前没有语义去重，这是待审计的限制。

v1采用`multiplier = 1 + strength*abs(F)`，默认strength0.5，范围[1,1.5]；`new_weight_i = original_weight_i * multiplier_turn`。**这是信念修正幅度的显著性假设，不假设F正负等于动作对错。** 原四区内部token选择保留，原零权重仍为零。若需要激活原Q4，需另做显式实验。

原weight_sum分母和外部KD系数不变，因此这是原KD内部的相对分配；不宣称自动减少总KD或学习出最优控制策略。没有新增观察loss、信念loss，也没有接入AgentOPSD优势替换。无F或strength0时原KD损失/梯度精确恢复（已做CPU回归）。

## 运行与保护

先在开发机拉代码。在空闲8×H100、镜像含`verl-agent`、共享目录已挂载的训练机执行：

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
bash examples/es_opd/run_belief_alfworld_1p7b.sh \
  --steps 150 --seed 0 --strength 0.5 \
  --output-root "checkpoints/esopd_belief_alfworld_1p7b_${run_stamp}" \
  2>&1 | tee "analysis/esopd_belief_alfworld_1p7b_${run_stamp}_launch.txt"
'
```

入口先跑独立3-update烟测，使用原完整horizon50与seen128末次验证，以覆盖实际运行长度；检查至少有非零任务优势、组内不同response、至少一组不同任务结果及可用F，再从基础模型新开`full/`训练150步。不是从旧checkpoint续训。验证完整性包括checkpoint publication marker、连续更新和固定面板。烟测失败即停止并保留failed.json；不停止其他作业、不安装包、不操作Git、不覆盖旧结果。共享代码在烟测期间变化会阻止进入正式训练。

任何连续10步全批任务优势为零会在下一次actor更新前中止；记录group/turn的独立response数量。这个保护不保证策略有效，只避免长期无任务RL信号仍静默继续。`rollout.seed`不能设置固定请求seed，引擎保持原默认seed。上面的1.7B命令使用0–7整组GPU；4B/8B同机分卡使用[并行说明](BELIEF_ALFWORLD_PARALLEL.zh-CN.md)中的通用入口。

运行目录包含：

- `smoke/`、`full/`的原配置、实际命令和源码SHA；初始/最终及逐步评估证据。
- `belief_route_metrics.jsonl`：已知F比例、修正幅度、权重质量、组内多样性和非零优势比例。
- `belief_route_features.jsonl.gz`：每步至多128个真实turn，含episode/turn、原始证据、prior预测/后验、F和倍率；每turn均匀抽至多16个token，记录原H/D归一化坐标、token位置及新旧权重。是有界抽样，不是完整逐token轨迹。

CPU配置展开（不加载权重/不执行训练）：

```bash
python -B -m benchmark.esopd_belief_alfworld --dry-run --output-root /tmp/belief-config-check
```

完成后在开发机使用`analysis/return_latest_results.sh`与`analysis/return_feedback_pilot.sh`回传；后者已增加该新目录和信念文件的采集。运行独立命名为`esopd_belief`，不替换原ESOPD成绩。

## 验证边界与下一步

已验证CPU数值、原目标退化一致性、Full/Null位置与原IDs保留、episode隔离、未知/遗忘/传输padding处理、配置兼容性及烟测失败保护。完整H100/FSDP仍需这次烟测确认。

正式比较应增加同配置原ESOPD、strength0控制、单步F/递归F和打乱F；本次单次新训练本身不能证明信念或第三轴带来因果收益。没有承诺超过历史最好分数。
