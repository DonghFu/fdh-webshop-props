# ALFWorld Qwen3 comparison

This matrix uses the local `Qwen3-4B` and `Qwen3-8B` folders, eight H100s, seed 0,
16 training tasks × 8 rollouts, 150 updates, and the same fixed 128-task ALFWorld
validation panel (seed 1000) for every full run. Validation is deterministic
(`do_sample=false`) and occurs every 10 steps. Each method writes its own
`train.log`, model checkpoints, `eval_panel.json`, and `completed.json` under
`checkpoints/alfworld_comparison/`. The matrix runs **all two-step smoke runs
first**, then the full runs **one at a time**, and stops on the first failure.

**Recipe provenance:** Earlier versions of `benchmark.alfworld_matrix` built
every method from one hand-written override dictionary. Those runs are custom
comparisons, not exact author-example reproductions. The current matrix reads
the trainer arguments from the checked-in ALFWorld example scripts for GRPO,
GiGPO, RLSD, and SDAR, and from the AgentOPSD author's
`examples/agentopsd_trainer/run_alfworld_3b.sh` at commit
`0c478b2d7cdc201d9b1f076ec5b3dec7e88a161b` (copied here under the
upstream Apache-2.0 license). StepOPSD still uses our paper-based trainer with
the SDAR example only as an environment/optimizer template; no verified author
StepOPSD training script was found. Example-derived output folders end in
`_script`, so they cannot overwrite or be confused with earlier matrix runs.
The RLSD example is the SDAR authors' reproduced baseline, not an RLSD-author
ALFWorld training script.

At launch, the matrix writes a reviewable `launch.sh` into each output folder
and executes it with Bash. It keeps the selected upstream example's shell setup
and trainer entry point. It replaces the example's hard-coded ALFWorld path,
proxy and placeholder WandB key, and uses matrix-prepared indicator parquets
instead of downloading Geometry3K into the shared home directory. The trainer
command in `launch.sh` is generated from the example's own arguments plus the
explicit adaptations below. This is an adapted example script, not an unedited
upstream run; the exact script executed is saved alongside `train.log`.

The adapter intentionally changes the example model to local Qwen3-4B/8B,
data and output paths, micro-batches (4 for 4B, 1 for 8B; log-probability
batches 8/4), vLLM GPU-memory utilization (0.50/0.45), eager/cache settings,
console-only logging, a deterministic fixed validation panel, checkpoints
every 10 updates, and a 150-update cap. The examples themselves use other
model sizes/families, micro-batch 32, vLLM utilization 0.6, eager/cache off,
sampled validation, and usually disable checkpoint saving. Thus the new runs
inherit **method-specific example settings** but are still adaptations for this
Qwen3 comparison, not exact paper training recipes. The example's validation
interval of 5 steps is retained. `completed.json` and `summary.tsv` record
the recipe source; older records are labeled `legacy_custom_matrix`.

| Name | Implementation | Distinguishing signal |
| --- | --- | --- |
| `grpo` | Existing local verl-agent | Group-relative outcome advantage |
| `gigpo` | Existing local verl-agent | GiGPO step-group advantage |
| `rlsd` | Existing local RLSD trainer | Skill-conditioned teacher probability ratio, clipped advantage weights |
| `sdar` | Existing local SDAR trainer | Confidence-gated privileged-context distillation |
| `stepopsd` | Paper-based reconstruction; no public official code found | ALFWorld action-only and Search/WebShop clean-step spans, successful-peer hindsight; stale teacher refreshed every 10 steps; bounded sign-preserving advantage shaping |
| `agentopsd` | [Author code](https://github.com/ZethWang/AgentOPSD) at `0c478b2d7cdc201d9b1f076ec5b3dec7e88a161b` | Turn-level belief recursion with signed multiplicative credit |
| `seed` | Isolated [author code](https://github.com/jinyangwu/SEED) at `2cf2fadca3c5aba28da68e8e1405182ba8d90e6c` | Stage-one hindsight-skill SFT, then self-evolving online distillation |

The copied AgentOPSD files are `verl/trainer/main_opsd.py`,
`verl/trainer/ppo/opsd_ray_trainer.py`, and `verl/trainer/ppo/opsd_utils.py`;
only an unavailable display-only import was removed. The isolated SEED tree
retains its own `verl`, `agent_system`, and license. Its ALFWorld environment
has a small local patch to use the same fixed evaluation panel. StepOPSD is
**not** an official-code reproduction. Its normalization uses mean absolute
modification per agent turn, then reapplies the clipping bound; the paper does
not specify the exact normalization formula in released text. The paper tests
ALFWorld and Search-QA; treating WebShop's entire generated response as a clean
step is an extension in this matrix, not an author-reported setting. WebShop
observations remain in prompts and are excluded from this causal step.
For Qwen3 WebShop runs, the action parser accepts a complete `<action>` pair
without requiring `<think>` to start inside the generated response; the chat
template may place the opening thinking tag in the prompt.

Search-QA and WebShop full comparisons use the same six methods on both Qwen3
models. Each run has 150 updates and checkpoints every 10 updates. Search uses
128 tasks × 8 rollouts for most methods, four agent turns, and a private
retriever on GPU 7; its GiGPO example instead uses 256 tasks × 5 rollouts.
WebShop uses 16 tasks × 8 rollouts, 15 turns, and the full product data. Runs
are sequential and stop on the first failure. Search results are written under
`checkpoints/search_comparison/`, and WebShop results under
`checkpoints/webshop_comparison/`. Search queues retrieval requests above eight
concurrent calls to avoid overwhelming its single local retriever. As in
`examples/search/retriever/retrieval_launch.sh`, FAISS runs on the dedicated
retriever GPU.

The GRPO, GiGPO, RLSD, and SDAR full commands read their trainer options from
the corresponding `examples/*/run_*` scripts at launch, preserving each
method's settings (including GiGPO's Search group size 5 and WebShop `mean_norm`
mode). The adapter replaces data/model paths, the 4B/8B memory settings,
four training GPUs, logging/checkpoint destinations, and the requested 150-step
budget with saves every 10 steps. These are adaptations, not byte-for-byte
example runs. StepOPSD and AgentOPSD have no matching `examples` trainers;
they use the SDAR Qwen3 environment recipe with their own algorithm entry
points and parameters. Existing smoke tests continue to use separate small
recipes. The two full matrices can be launched with:

```bash
bash benchmark/run_search_webshop_matrix_full.sh search
bash benchmark/run_search_webshop_matrix_full.sh webshop
```

## Server workflow

Clone this repository on the server under `/gemini/space/sqs1/AgentRLOPD` and
activate the existing `verl-agent` environment. Keep the previous `SDAR` folder
until the new smoke runs pass.

```bash
cd /gemini/space/sqs1
git clone https://gitservice.cstcloud.cn/sunqingshuai/AgentRLOPD.git AgentRLOPD
cd AgentRLOPD
conda activate verl-agent
export ALFWORLD_DATA=/gemini/space/sqs1/datasets/alfworld
export MODELS_ROOT=/gemini/space/sqs1/models
python -m unittest benchmark.test_alfworld_matrix -v
```

For SEED, first run the **author's** hindsight-skill SFT pipeline for each
base model. The Qwen-self configuration uses the local policy vLLM service
for skill generation. The 1-GPU/1-epoch smoke SFT checkpoint is separate
from the full 8-GPU/3-epoch checkpoint. This stage can take substantial time.

```bash
bash benchmark/prepare_seed_sft.sh 4b smoke
bash benchmark/prepare_seed_sft.sh 4b full
bash benchmark/prepare_seed_sft.sh 8b smoke
bash benchmark/prepare_seed_sft.sh 8b full
```

Now run the complete RL matrix. All eight configurations (seven requested
methods plus the SFT-initialized GRPO control) smoke-test on both models
before **any** full RL run begins:

```bash
python -m benchmark.alfworld_matrix --stage all --models 4b 8b --methods grpo gigpo rlsd sdar stepopsd agentopsd seed grpo_seedinit --dry-run
python -m benchmark.alfworld_matrix --stage preflight --models 4b 8b --methods grpo gigpo rlsd sdar stepopsd agentopsd seed grpo_seedinit
mkdir -p checkpoints/alfworld_comparison
set -o pipefail
python -m benchmark.alfworld_matrix --stage all --models 4b 8b --methods grpo gigpo rlsd sdar stepopsd agentopsd seed grpo_seedinit 2>&1 | tee checkpoints/alfworld_comparison/matrix.log
```

The full exported models must exist as
`$MODELS_ROOT/Qwen3-4B-alfworld-seed-sft` and
`$MODELS_ROOT/Qwen3-8B-alfworld-seed-sft`; override with `SEED_SFT_4B` and
`SEED_SFT_8B` if needed. The matrix refuses to label base-model SEED RL as
full SEED when these checkpoints are missing.

After any set of runs, create a panel-checked summary with
`python -m benchmark.report`; it writes
`checkpoints/alfworld_comparison/summary.tsv` and prints the same table.

SEED begins RL from a separately fine-tuned model, so its result reflects
both stages. `grpo_seedinit` starts GRPO from the **same** SFT checkpoint to
isolate SEED's RL-stage gain. The first six baselines use the unmodified Qwen3
base model. Qwen3 8B
memory and SEED's long analysis context still require real server smoke runs;
local checks cannot establish GPU viability.

## AppWorld: three Qwen3 scales and seven methods

See [the AppWorld deployment and training guide](../examples/appworld_comparison/README.zh-CN.md).
`benchmark.appworld_data` pins the official encrypted benchmark bundle and real
task IDs; `benchmark.appworld_probe` verifies the independent CPU simulator;
`benchmark.appworld_matrix` launches Qwen3-1.7B/4B/8B with GRPO, GiGPO, RLSD,
SDAR, StepOPSD, AgentOPSD and ESOPD. Local CPU integration/configuration checks
passed; GPU training requires a server smoke run. This is an AppWorld adaptation
of the project's methods, not a claim of published AppWorld paper scores.
