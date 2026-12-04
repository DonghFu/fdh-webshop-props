"""Launch WebShop online-skill PROPS on four local GPUs."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile

from omegaconf import OmegaConf

from .deepseek import DEFAULT_BASE_URL, DEFAULT_KEY_FILE, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).with_name('grpo_reference.yaml').resolve().parents[2]


def recipe(args):
    from benchmark.onep7_comparison import build_command, resolve
    from es_opd.validation import validate_config

    defaults = resolve(build_command("alfworld", "esopd", args.output, 0, 150))
    cfg = OmegaConf.load(Path(__file__).with_name("grpo_reference.yaml"))
    cfg.algorithm.es_opd = defaults.algorithm.es_opd
    cfg.algorithm.norm_adv_by_std_in_grpo = True
    cfg.algorithm.grpo_mean_std_cross_steps = True
    cfg.algorithm.es_opd.merge_with(dict(
        reuse_distribution_forward=False, divergence="fkl", schedule="fixed", routing="uniform",
        aux_normalization="valid_tokens", policy_global_token_mean=True, props_run=True,
        topk=16, coef=.1, forward_micro_batch_size=1, aux_warmup_steps=0, aux_ramp_steps=0,
    ))
    cfg.algorithm.props = dict(teacher_model=DEFAULT_MODEL, teacher_base_url=DEFAULT_BASE_URL,
                               teacher_key_file=DEFAULT_KEY_FILE, guided_coef=1.0,
                               distill_coef=.1, max_hint_tokens=384, api_workers=16,
                               env_workers=32, fixture=args.fixture)
    cfg.data.merge_with(dict(train_files=str(args.data / "train.parquet"),
                             val_files=str(args.data / "test.parquet"),
                             max_response_length=args.response_length,
                             val_batch_size=args.validation_tasks))
    actor = cfg.actor_rollout_ref.actor
    actor.clip_ratio_c = None
    actor.use_invalid_action_penalty = True
    actor.invalid_action_penalty_coef = .01
    actor.ppo_micro_batch_size_per_gpu = args.actor_microbatch
    actor.prefetch_minibatches = args.prefetch_minibatches
    actor.fsdp_config.optimizer_offload = True
    cfg.actor_rollout_ref.model.path = str(args.model.resolve())
    cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = 4
    cfg.actor_rollout_ref.rollout.gpu_memory_utilization = .45
    cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu = 4
    cfg.actor_rollout_ref.rollout.val_kwargs.temperature = 0
    cfg.actor_rollout_ref.rollout.val_kwargs.do_sample = False
    cfg.env.rollout.n = 1  # Training replicas are opened by the PROPS collector.
    cfg.env.max_steps = args.horizon
    cfg.env.webshop.pop("eval_task_ids_file", None)
    cfg.env.webshop.final_eval_all = False
    cfg.env.webshop.shared_goal_order_seed = 0
    cfg.trainer.merge_with(dict(
        experiment_name=args.output.name, n_gpus_per_node=4, total_training_steps=args.steps,
        total_epochs=args.steps, test_freq=-1 if args.smoke else 5,
        save_freq=-1 if args.smoke else 10, val_before_train=False, resume_mode="disable",
        resume_from_path=None, default_local_dir=str(args.output / "checkpoints"),
        rollout_data_dir=str(args.output / "rollouts"), validation_data_dir=str(args.output / "validation"),
        max_actor_ckpt_to_keep=None,
    ))
    cfg.ray_init.include_dashboard = False
    validate_config(cfg)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=WORKSPACE / "models/Qwen3-1.7B")
    parser.add_argument("--data", type=Path, required=True, help="Directory containing train/test placeholder Parquet")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--response-length", type=int, default=512)
    parser.add_argument("--validation-tasks", type=int, default=128)
    parser.add_argument("--prefetch-minibatches", action="store_true")
    parser.add_argument("--actor-microbatch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fixture", action="store_true", help="Use deterministic test skills for a smoke run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.data = args.data.resolve()
    if args.fixture and not args.smoke:
        parser.error("--fixture requires --smoke")
    if min(args.steps, args.horizon, args.response_length, args.validation_tasks) < 1:
        parser.error("Step, horizon, response length and validation sizes must be positive")
    for path in (args.model / "config.json", args.data / "train.parquet", args.data / "test.parquet"):
        if not path.is_file():
            parser.error(f"Missing {path}")
    cfg = recipe(args)
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    with open("/tmp/webshop-online-props-gpu-0-3.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                       "--format=csv,noheader,nounits"], text=True).splitlines()
        if len(gpu) != 4 or any(int(value) > 1024 for value in gpu):
            raise RuntimeError(f"Expected four idle GPUs, used MiB = {gpu}")
        args.output.mkdir(parents=True, exist_ok=False)
        cfg.ray_init._temp_dir = tempfile.mkdtemp(prefix="wprops-", dir="/tmp")
        OmegaConf.save(cfg, args.output / "resolved.yaml", resolve=True)
        from verl.trainer.main_sdar import run_sdar
        import ray
        try:
            run_sdar(cfg)
        finally:
            ray.shutdown()


if __name__ == "__main__":
    main()
