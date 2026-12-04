# WebShop PROPS 正增益门控与 Beta 权重

两版使用同一份 WebShop PROPS 训练代码，门控实现在 `variants/` 中单独保存。

| 启动参数 | 服务器实验 | OPSD 权重 |
| --- | --- | --- |
| `binary` | `props_webshop_gain_gate_top16_20261201_151530_1642` | Guided 比 Base 多答对至少一条时为 0.1，其他情况为 0。 |
| `beta` | `props_webshop_new_method_20261204_172222_1635` | 正增益时按 Beta(1,1) 后验均值差加权，依次为 0.07、0.08、0.09、0.10。打平或变差时为 0。 |

记 Guided 比 Base 多答对的轨迹数为 `d`。每组采样 4 条，Beta(1,1) 后验的平均成功率差为 `d / 6`，最大为 `4 / 6`。`beta` 在 `d > 0` 时使用 `0.1 × (1 + d / 6) / (1 + 4 / 6) = 0.06 + 0.01d`。两版都只在 Base 轨迹上计算 OPSD，使用教师 Top-16 与尾部桶的前向 KL。

## 复现

两版共同使用 Qwen3-1.7B、4 张 GPU、vLLM TP=2、每步 16 题和每题 Base 4 条加 Guided 4 条。两组 GRPO 权重均为 1。Actor 全局 minibatch 为 64，每卡 microbatch 为 4。训练 150 步，每 5 步在相同的 [128 题清单](eval_panel.json) 上无 skill 贪心评测，每 10 步例行保存。

在可见 4 张 NVIDIA GPU 的 Linux 主机上，按 [运行环境清单](../../verl-agent/) 准备 `verl-agent` 和 Java 11。准备 Qwen3-1.7B 权重、带索引的 WebShop-1K 商品目录，以及[训练与验证 Parquet](../../webshop-online-props-data/)。使用包含提交历史的 Git 克隆。

```bash
export WEBSHOP_VERL_ENV=/absolute/path/to/verl-agent
export WEBSHOP_MODEL_DIR=/absolute/path/to/Qwen3-1.7B
export WEBSHOP_ASSETS_DIR=/absolute/path/to/webshop-1k
export WEBSHOP_PARQUET_DIR=/absolute/path/to/webshop-online-props-data
export WEBSHOP_SKILL_API_KEY_FILE=/absolute/path/to/skill-api-key-file

bash experiments/webshop_gain_gate_top16/run.sh binary /absolute/path/to/runs/props-binary
bash experiments/webshop_gain_gate_top16/run.sh beta /absolute/path/to/runs/props-beta
```

凭据文件只包含一行 API key，放在仓库外。skill 服务的接口与模型由 [`resolved.template.yaml`](resolved.template.yaml) 指定。使用独立 Java 安装时，把 `JAVA_HOME` 指向 Java 11 目录。命令末尾追加 `--prepare-only` 可生成运行配置和本地源码快照。

以相同版本和输出目录重新运行时，监督进程会加载最近完整的 checkpoint 及采样器状态。训练保留 HTTP 400 换题、HTTP 429 退避和共享存储 I/O 恢复。每卡 microbatch 在 CUDA OOM 后按 4 → 2 → 1 回退。

## 代码来源

`run.sh` 从仓库提交 `cf3420ae806a580d4f5d5e02c6b43838d747091a` 取出 `AgentRLOPD` 依赖，再应用 `source/` 中两版共用的训练文件及对应的 `variants/*/skills.py`。两份门控实现逐字节对照服务器快照。共用的 skill API 客户端通过 `WEBSHOP_SKILL_API_KEY_FILE` 读取凭据。`recovery/` 包含训练入口和恢复逻辑。相关框架版权与许可见 [AgentRLOPD 许可](../../AgentRLOPD/LICENSE) 和 [Notice](../../AgentRLOPD/Notice.txt)。
