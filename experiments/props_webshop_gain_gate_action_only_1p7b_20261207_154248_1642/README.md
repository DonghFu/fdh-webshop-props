# WebShop PROPS 动作块 OPSD

实验 `props_webshop_gain_gate_action_only_1p7b_20261207_154248_1642` 使用 Qwen3-1.7B 从基座训练 150 步。每步采 16 题，每题各采 4 条 Base 和 4 条 Guided，最多交互 30 轮。使用 4 张 GPU，vLLM TP 为 2，Actor 每卡 microbatch 为 1。在线 skill 由 `deepseek-v4.1-flash-1017` 生成。

每题 Guided 的成功数严格高于 Base 时，在 Base 轨迹上启用 OPSD，权重为 0.1，其余题权重为 0。Teacher 和 student 的打分输入都移除当前轮学生的 reasoning。两侧使用同一段原始动作 token 作为打分目标，包含 `<action>`、动作正文和 `</action>`。Teacher 输入额外带 skill。蒸馏采用教师 Top-16 与尾部桶的前向 KL，按每条轨迹的动作块 token 数归一。GRPO 继续使用完整轨迹。

每 5 步在[固定 128 题](eval_panel.json)上贪心验证。训练结束后，用 128 题成功率最高的检查点，在互斥的[剩余 372 题](evaluation/test372/tasks.json)上贪心评测。每 10 步例行保存，保留最佳、最近两次例行保存以及第 30、60、90、120、150 步。

## 配置快照

[resolved.yaml](resolved.yaml) 取自第 2 次启动的生效配置。本机路径通过 OmegaConf 环境变量传入。[provenance.json](provenance.json) 记录原始与发布配置、训练源码快照、模型、数据和题单的校验值。动作块 OPSD、HTTP 400 换题和 I/O 续跑由对应的训练与启动代码实现。

| 环境变量 | 路径 |
| --- | --- |
| `WEBSHOP_RUN_DIR` | 本次运行目录，内含 `eval_panel.json`。 |
| `WEBSHOP_MODEL_DIR` | Qwen3-1.7B 模型目录。 |
| `WEBSHOP_PARQUET_DIR` | 含 `train.parquet` 和 `test.parquet` 的目录。 |
| `WEBSHOP_ALFWORLD_SKILLS_DIR` | 基础框架的 `AgentRLOPD/skills/alfworld` 配置路径。 |
| `WEBSHOP_LEGACY_TOKENIZER_DIR` | 保留在 critic 和 reward model 配置中的 tokenizer 路径。 |
| `WEBSHOP_RAY_TEMP_DIR` | 本机 Ray 临时目录。 |
| `WEBSHOP_SKILL_API_KEY_FILE` | 仓库外的 API 凭据文件。 |
