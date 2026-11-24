"""Run ALFWorld baselines sequentially on a common, fixed evaluation panel.

Run ``python -m benchmark.alfworld_matrix --dry-run`` before server execution.
SEED uses its isolated upstream implementation and requires a stage-one SFT model.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark.alfworld_example_recipe import EXAMPLES, build_example_command, render_example_script


ROOT = Path(__file__).resolve().parents[1]
SEED_ROOT = ROOT / "third_party" / "SEED"
METHODS = ("grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd", "seed")
CONTROL_METHODS = ("grpo_seedinit",)
MODELS = {"1.7b": "Qwen3-1.7B", "4b": "Qwen3-4B", "8b": "Qwen3-8B"}
ENTRY = {
    "grpo": "verl.trainer.main_ppo",
    "gigpo": "verl.trainer.main_ppo",
    "rlsd": "verl.trainer.main_rlsd",
    "sdar": "verl.trainer.main_sdar",
    "stepopsd": "verl.trainer.main_step_opsd",
    "agentopsd": "verl.trainer.main_opsd",
    "seed": "verl.trainer.main_ppo",
    "grpo_seedinit": "verl.trainer.main_ppo",
}


def override(key, value, add=False):
    return ("+" if add else "") + key + "=" + json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def model_path(size, method):
    models_root = Path(os.getenv("MODELS_ROOT", "/gemini/space/sqs1/models"))
    if method in {"seed", "grpo_seedinit"}:
        return Path(os.getenv(f"SEED_SFT_{size.upper()}", str(models_root / f"{MODELS[size]}-alfworld-seed-sft")))
    return models_root / MODELS[size]


def run_dir(method, size, stage, seed):
    recipe = "_script" if method in EXAMPLES else ""
    return ROOT / "checkpoints" / "alfworld_comparison" / f"{method}_{size}_s{seed}_{stage}{recipe}"


def build_command(method, size, stage, seed, episode_metrics=False):
    if method not in METHODS + CONTROL_METHODS or size not in MODELS or stage not in {"smoke", "full"}:
        raise ValueError((method, size, stage))
    smoke = stage == "smoke"
    root = SEED_ROOT if method == "seed" else ROOT
    name = f"alfworld_{method}_{size}_s{seed}_{stage}"
    out = run_dir(method, size, stage, seed)
    data_dir = ROOT / "data" / "alfworld_comparison" / stage
    if method in EXAMPLES:
        command, _ = build_example_command(ROOT, method, size, stage, seed,
                                           model_path(size, method), data_dir, out)
        if episode_metrics:
            command.append(override("trainer.report_episode_metrics", True, add=True))
        return ROOT, command
    common = {
        "data.train_files": str(data_dir / "train.parquet"),
        "data.val_files": str(data_dir / "test.parquet"),
        "data.train_batch_size": 8 if smoke else 16,
        "data.val_batch_size": 16 if smoke else 128,
        "data.max_prompt_length": 2048,
        "data.max_response_length": 512,
        "data.filter_overlong_prompts": True,
        "data.truncation": "left" if method == "seed" else "error",
        "data.return_raw_chat": True,
        "actor_rollout_ref.model.path": str(model_path(size, method)),
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 256,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1 if size == "8b" else 4,
        "actor_rollout_ref.actor.use_kl_loss": True,
        "actor_rollout_ref.actor.kl_loss_coef": .01,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.fsdp_config.param_offload": False,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": False,
        "actor_rollout_ref.actor.use_invalid_action_penalty": True,
        "actor_rollout_ref.actor.invalid_action_penalty_coef": .1,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 2,
        "actor_rollout_ref.rollout.gpu_memory_utilization": .45 if size == "8b" else .5,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.free_cache_engine": True,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 4 if size == "8b" else 8,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 4 if size == "8b" else 8,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "actor_rollout_ref.rollout.val_kwargs.temperature": .4,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "algorithm.use_kl_in_reward": False,
        "algorithm.adv_estimator": "gigpo" if method == "gigpo" else "seed" if method == "seed" else "grpo",
        "env.env_name": "alfworld/AlfredTWEnv",
        "env.seed": seed,
        "env.max_steps": 8 if smoke else 50,
        "env.rollout.n": 8,
        "env.resources_per_worker.num_cpus": .1,
        "env.alfworld.fixed_eval": True,
        "env.alfworld.eval_panel_seed": 1000,
        "trainer.logger": ["console"],
        "trainer.project_name": "alfworld_comparison",
        "trainer.experiment_name": name,
        "trainer.n_gpus_per_node": 8,
        "trainer.nnodes": 1,
        "trainer.ray_wait_register_center_timeout": 600,
        "trainer.critic_warmup": 0,
        "trainer.total_training_steps": 2 if smoke else 150,
        "trainer.total_epochs": 150,
        "trainer.save_freq": 10 if method == "stepopsd" else (1 if smoke else 10),
        "trainer.test_freq": 1 if smoke else 10,
        "trainer.val_before_train": False if smoke else True,
        "trainer.default_local_dir": str(out),
        "trainer.resume_mode": "disable",
    }
    extra = {}
    if method == "gigpo":
        extra.update({"algorithm.gamma": .95, "algorithm.gigpo.step_advantage_w": 1.0,
                      "algorithm.gigpo.mode": "mean_std_norm"})
    elif method == "rlsd":
        extra.update({"algorithm.rlsd.rlsd_lambda": .5, "algorithm.rlsd.warmdown_steps": 100,
                      "algorithm.rlsd.clip_eps": .2, "algorithm.rlsd.skills_dir": str(ROOT / "skills/alfworld"),
                      "algorithm.rlsd.skill_all": False})
    elif method == "sdar":
        extra.update({"algorithm.sdar.sdar_coef": .01, "algorithm.sdar.gate_beta": 5.,
                      "algorithm.sdar.skills_dir": str(ROOT / "skills/alfworld"),
                      "algorithm.sdar.skill_all": False})
    elif method == "stepopsd":
        extra.update({"algorithm.step_opsd.mix_lambda": .2, "algorithm.step_opsd.warmdown_steps": 50,
                      "algorithm.step_opsd.clip_eps": .2, "algorithm.step_opsd.stale_refresh_steps": 10})
    elif method == "agentopsd":
        extra.update({"algorithm.opsd.v0_prior": .5, "algorithm.opsd.belief_mult": True,
                      "algorithm.opsd.mult_lambda": .5, "algorithm.opsd.granularity": "turn",
                      "algorithm.opsd.signed": True, "algorithm.opsd.skills_dir": str(ROOT / "skills/alfworld"),
                      "algorithm.opsd.skill_all": False})
    elif method == "seed":
        common["env.history_length"] = 5
        common["actor_rollout_ref.rollout.max_model_len"] = 20480
        common["actor_rollout_ref.rollout.max_num_batched_tokens"] = 20480
        common["actor_rollout_ref.actor.opd_loss_coef"] = .01
        common["actor_rollout_ref.actor.opd_gate_beta"] = 5.
        common["actor_rollout_ref.actor.skill_gen_micro_batch_size_per_gpu"] = 1
        extra.update({"algorithm.gamma": .95, "algorithm.seed.mode": "mean_std_norm",
                      "algorithm.seed.skill_mode": "episode_only",
                      "algorithm.seed.analysis_backend": "policy_vllm",
                      "algorithm.seed.analysis_prompt_version": "seed",
                      "algorithm.seed.analysis_include_episode_summary": True,
                      "algorithm.seed.enable_analysis": True,
                      "algorithm.seed.selector": "llm"})
    overrides = [override(k, v, add=k in {"env.alfworld.fixed_eval", "env.alfworld.eval_panel_seed"})
                 for k, v in common.items()]
    overrides += [override("data.apply_chat_template_kwargs.enable_thinking", False, add=True)]
    overrides += [override(k, v, add=method in {"rlsd", "sdar", "stepopsd", "agentopsd"}) for k, v in extra.items()]
    if episode_metrics:
        if method == "seed":
            raise ValueError("The isolated upstream SEED trainer does not implement episode metrics")
        overrides.append(override("trainer.report_episode_metrics", True, add=True))
    return root, [sys.executable, "-m", ENTRY[method], *overrides]


def prepare_data(stage):
    from datasets import Dataset
    sizes = (8, 16) if stage == "smoke" else (16, 128)
    folder = ROOT / "data" / "alfworld_comparison" / stage
    folder.mkdir(parents=True, exist_ok=True)
    for split, size in zip(("train", "test"), sizes):
        path = folder / f"{split}.parquet"
        if path.exists():
            import pyarrow.parquet as pq
            try:
                if pq.read_metadata(path).num_rows == size:
                    continue
            except (OSError, ValueError):
                pass
        rows = [{"data_source": "text", "prompt": [{"role": "user", "content": ""}],
                 "ability": "agent", "extra_info": {"split": split, "index": i}} for i in range(size)]
        with tempfile.NamedTemporaryFile(dir=folder, prefix=f".{split}.",
                                         suffix=".parquet", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            Dataset.from_list(rows).to_parquet(str(temporary_path))
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def preflight(methods, models):
    if not Path(os.getenv("ALFWORLD_DATA", "/gemini/space/sqs1/datasets/alfworld")).is_dir():
        raise FileNotFoundError("Set ALFWORLD_DATA to the server's ALFWorld dataset")
    for size in models:
        for method in methods:
            path = model_path(size, method)
            if not (path / "config.json").is_file():
                hint = " Run SEED stage-one skill SFT first and set SEED_SFT_4B/8B." if method == "seed" else ""
                raise FileNotFoundError(f"{method}/{size}: missing model {path}.{hint}")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise RuntimeError(f"Expected 8 visible H100 GPUs, found {torch.cuda.device_count()}")
    for index in range(8):
        if "H100" not in torch.cuda.get_device_name(index):
            raise RuntimeError(f"GPU {index} is not an H100: {torch.cuda.get_device_name(index)}")
    for package in ("ray", "vllm", "hydra", "datasets", "flash_attn", "tensordict"):
        __import__(package)


def execute(root, cmd, log_path, method):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "PYTHONPATH": str(root)}
    if method == "gigpo":
        # The checked-in Qwen3 ALFWorld GiGPO example uses FlashAttention.
        environment["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, cwd=root, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "smoke", "full", "all"), default="preflight")
    parser.add_argument("--methods", nargs="+", choices=METHODS + CONTROL_METHODS, default=list(METHODS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["4b", "8b"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--episode-metrics", action="store_true", help="Also report one outcome per trajectory in the local trainer")
    args = parser.parse_args(argv)
    stages = ("smoke", "full") if args.stage == "all" else ((args.stage,) if args.stage != "preflight" else ())
    for stage in stages:
        for size in args.models:
            for method in args.methods:
                root, cmd = build_command(method, size, stage, args.seed, args.episode_metrics)
                if method in EXAMPLES:
                    target = run_dir(method, size, stage, args.seed) / "launch.sh"
                    print(f"[{stage}] {method}/{size}: generate {target} from {EXAMPLES[method]}; "
                          f"trainer command: {shlex.join(cmd)}", flush=True)
                else:
                    print(f"[{stage}] {method}/{size}: cd {root} && {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return 0
    os.environ.setdefault("ALFWORLD_DATA", "/gemini/space/sqs1/datasets/alfworld")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    preflight(args.methods, args.models)
    if not stages:
        print("Preflight passed")
        return 0
    for stage in stages:
        prepare_data(stage)
        for size in args.models:
            for method in args.methods:
                root, cmd = build_command(method, size, stage, args.seed, args.episode_metrics)
                folder = run_dir(method, size, stage, args.seed)
                if folder.exists() and any(folder.iterdir()):
                    raise FileExistsError(f"Run directory is nonempty: {folder}; refusing to overwrite")
                print(f"Starting {method}/{size}/{stage}", flush=True)
                if method in EXAMPLES:
                    folder.mkdir(parents=True, exist_ok=True)
                    launch_script = folder / "launch.sh"
                    launch_script.write_text(render_example_script(ROOT, method, cmd), encoding="utf-8")
                    command_to_run = ["bash", str(launch_script)]
                    print(f"Executing adapted example script: {launch_script}", flush=True)
                else:
                    command_to_run = cmd
                status = execute(root, command_to_run, folder / "train.log", method)
                if status:
                    raise RuntimeError(f"{method}/{size}/{stage} failed with exit code {status}; see {folder / 'train.log'}")
                if not (folder / "eval_panel.json").is_file():
                    raise RuntimeError(f"{method}/{size}/{stage} did not create the fixed evaluation panel")
                (folder / "completed.json").write_text(json.dumps({"method": method, "model": size,
                    "stage": stage, "seed": args.seed, "status": "completed",
                    "recipe": EXAMPLES.get(method, "local_seed_recipe")}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
