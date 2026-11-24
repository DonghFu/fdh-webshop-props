# Search-QA 4B HDF/P3：探索性全量150步

复用已经跑通的P3损失、teacher、冻结校准、三视图评分和检索生命周期；没有改评分源码，因此兼容的alignment_v2校准不需要因新增启动器重新生成。旧20步矩阵仍锁定20步，保持原样。

本入口只支持Search-QA Qwen3-4B。从基础模型重新开始，不从20步checkpoint续训。先运行独立1步P3烟测（训练侧dev32）；通过后，另从基础模型初始化150步正式数据训练。

与短实验的明确区别：

- 训练：原`SEARCH_PROCESSED/train.parquet`全量文件；短实验保留出的audit16/dev32也回到训练总体，不再称dev32为这次的独立评估。
- 测试：原`test.parquet`的51713题、七数据源，batch512，保留源配置的temperature=.4、do_sample=true；初始及150步末各验证一次。与20步实验的greedy dev32不可直接比较数值。
- 150次更新；保留学习率1e-6及warmup ratio=.1，因此约15步warmup，短实验约2步。train batch128、group8、horizon4/history4、prompt4096/response512不变。
- KD系数.001、观察系数.01、gate_mean=.1、每步最多64个观察turn及原预算归一化均不变。只跑P3；不根据正式测试成绩自动调参、挑checkpoint或宣称比P0/P4更好。
- 每10步保存，保留最近2份actor；输出`P3/`和独立`smoke_P3/`。记录数据SHA和校准SHA；失败保留日志，一项失败即停止。
- GPU0–3训练、4–7检索，需要空闲8卡。全量初始验证可能耗时较久，此时没有训练更新进度是正常阶段。

开发机更新代码，训练机运行：

```bash
bash -lc '
set -eo pipefail
cd /gemini/space/sqs1/AgentRLOPD
run_stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_${BASHPID}
mkdir -p analysis
bash examples/es_opd/run_feedback_full_search_4b.sh \
  --steps 150 \
  --audit-root checkpoints/feedback_signal_audit_4b_s0_alignment_v2/search \
  --output-root "checkpoints/feedback_full_search_4b_150_${run_stamp}" \
  2>&1 | tee "analysis/feedback_pilot_search_full_4b_${run_stamp}_launch.txt"
'
```

入口内含模型/数据/E5/Conda/代理/线程环境默认值。旧校准、模型、技能或评分身份不兼容时会在加载训练模型前拒绝，不会跳过校验；按实际报错重新审计，不能直接复制旧通过标记。

完成后使用已有开发机回传流程：`bash analysis/return_latest_results.sh`和`bash analysis/return_feedback_pilot.sh`。已扩展采集器支持`feedback_full_search_4b_*`，不回传权重；协议单独标记`feedback_official_full_v1`及`feedback_full`，不会混入20步pilot或冒充旧ESOPD主表结果。

本机只完成CPU配置、隔离与采集检查。新增全量入口的H100完整运行尚待实际验证；20步实验未显示真实F收益，本次150步是探索性长程验证。

2026-11-03回传复盘发现：旧反馈source_config加入的`rollout.seed=0`被当前vLLM适配器同时传入每条请求的SamplingParams，重复提示产生相同续写；本次P3有100/150步优势全零。现移除反馈入口的请求seed，保留引擎默认seed0及env/data seed0。新配置与旧审计保存配置不一致，应在新审计目录重做审计和采样多样性验证，不能绕过兼容检查。CPU回归通过，修复后H100尚待验证；不应立即照旧目录启动150步。详见[真实证据与分析](../../analysis/search_p3_full_review_20261103/report.md)。
