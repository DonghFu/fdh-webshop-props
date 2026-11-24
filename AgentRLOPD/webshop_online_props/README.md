# WebShop online-skill PROPS

使用 1635 的 `/gemini/space/fdh/verl-agent` 环境和 4 张 GPU。WebShop 任务由环境提供，Parquet 仅提供 16 条训练和 128 条评测占位记录。

```bash
cd /gemini/space/fdh/AgentRLOPD
bash webshop_online_props/run.sh \
  --data /gemini/space/fdh/webshop-online-props-data \
  --output /gemini/space/fdh/experiments/props-webshop-online-$(date +%Y%m%d_%H%M%S)
```

默认 Qwen3-1.7B、150 个全局步、最多 30 轮、vLLM TP 2、Actor minibatch 64、每卡 microbatch 1。训练每步抽 16 道题。每题从初始状态采 4 条 Base，DeepSeek 根据任务和 4 条轨迹的成败、动作及反馈生成 6 条新规则，随后从初始状态采 4 条 Guided。技能按 step 和任务写入 `checkpoints/props/online_skills/`。同一任务在之后被再次采中时会重新生成技能。

轨迹回报为成功指示值减去每次无效动作 0.01。轨迹优势为 `0.8 * (R - 本组 4 条平均回报) + 0.2 * (R - 同题 8 条平均回报)`，在每条轨迹参与训练的响应 token 上使用。策略损失按 token、turn、轨迹、任务聚合，Guided 组系数为 0.3。OPSD 使用相同的技能作 PI 对 Base 响应评分，题级权重为 Guided 相对 Base 的正成功率差，平局为 0.125，负增益为 0，蒸馏系数为 0.1。

DeepSeek 凭据通过 `LLM_JUDGE_API_KEY`、`DEEPSEEK_API_KEY` 或 `/gemini/space/fdh/.secrets/deepseek_api_key` 提供。可用 `--dry-run` 查看配置，或加 `--smoke --steps 2 --horizon 3 --response-length 192 --validation-tasks 4` 完成短测试，短测试跳过评测和保存。

正式训练在同一份目标顺序上划分训练和验证。先从前 500 个目标中按规范化指令去重，再剔除训练侧的同文任务。启动时把固定的 128 个验证任务 ID 和目标顺序指纹写入 `eval_panel.json`。

每 5 步贪心评测。每 10 步例行保存，若其他评测步刷新最佳也保存。保留最近两次例行保存、最佳验证成功率和最终步，并生成 `best`、`final` 链接。正式配置的 Actor minibatch 为 64，每卡 microbatch 为 1，优化器状态 CPU offload。rollout 和参考策略的每卡 logprob microbatch 均为 4，OPSD 教师前向 microbatch 为 1，vLLM 显存比例为 0.45。
