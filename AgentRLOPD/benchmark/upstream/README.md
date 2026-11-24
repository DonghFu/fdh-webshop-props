# SDAR official-source control

`SDAR_29dcb12.tar.xz` is the complete, unmodified `git archive` of
[ZJU-REAL/SDAR at 29dcb12a55d8fc17ba6ae03fd0a69048f43051f3](https://github.com/ZJU-REAL/SDAR/tree/29dcb12a55d8fc17ba6ae03fd0a69048f43051f3).
It includes all 1,358 tracked files, including the original examples, trainer,
rollout, environment, reward and skill files. It excludes `.git` and external
downloaded data, models and indexes. The manifest records the archive checksum
and SHA256 of every file. `SDAR_LICENSE.txt` reproduces its Apache-2.0 license;
the archive also retains LICENSE and Notice.txt.

This snapshot is transported through the user's existing Git workflow so the
training container does not need GitHub access. The control runner verifies it
and extracts a fresh source directory for every run, then imports that source
using an isolated cwd/PYTHONPATH. It does not install a new editable package.

The original Qwen3 examples use Qwen3-1.7B and **2 GPUs**. The paper says **8 H800**.
`--layout example2` retains the script resource settings. `--layout paper8`
changes only `trainer.n_gpus_per_node=8`; it does not establish full paper
equivalence (e.g. fixed validation IDs and the paper's 1,000-task subset are not
published by these example scripts). Algorithm and resource overrides are
explicitly recorded in `reference.json`.

The machine-specific shell header is skipped: upstream GRPO includes broad
process kills, hardcoded proxy/JVM settings and an unrelated Conda activation.
The original trainer command is copied verbatim, including its variable values.
The controlled header disables shell splitting/globbing for upstream's unquoted
`$@`. Overrides change model/data paths, console logging, output identity,
resume-disable, and eval-only mode; paper8 additionally changes GPU count.
The 16/128 text placeholder rows match the text branch of official `prepare.py`;
the original geometry3k download supplies no actual WebShop questions.

External WebShop data/index folders are linked into the isolated copy; index
selection, goal sampling, projection, reward, all training code and skills remain
unchanged. These inherited choices may themselves explain discrepancies and
are deliberately preserved for this control. The existing 4B/8B launcher and
active jobs are not changed. This runner accepts only Qwen3-1.7B: running an
unpatched original tree on untied-head Qwen3-8B could reintroduce the previously
diagnosed vLLM 0.8.2 weight-loading problem.

After the returned CPU probe confirmed the shared `indexes` contains 1,181,370
documents while `indexes_1k` contains exactly the 1,000 catalog ASINs, an opt-in
`--retrieval catalog1k` control was added. It changes only the **isolated copy's**
`search_engine/indexes` symlink to the existing shared `indexes_1k`. Original
source, BM25 parameters, prompts, model, seed, task sampling and rewards remain
unchanged. It does not rebuild, rename or modify any shared index. The default
`--retrieval original` preserves previous runs; do not mix the two conditions
in a result table. Initial-evaluation differences must be measured on the GPU;
diagnostic category-query hit counts are not task-success measurements.
