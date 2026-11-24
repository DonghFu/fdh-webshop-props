"""Resume an interrupted ALFWorld run with its original logged Hydra options.

The checkpoint tracker is written only after all shards and the dataloader
state have been saved. A failed, partially written later step is never used.
"""

import argparse
import ast
import json
import shlex
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HYDRA_PREFIX = "Error executing job with overrides: "
ENTRY = {
    "grpo": "verl.trainer.main_ppo",
    "gigpo": "verl.trainer.main_ppo",
    "rlsd": "verl.trainer.main_rlsd",
    "sdar": "verl.trainer.main_sdar",
    "stepopsd": "verl.trainer.main_step_opsd",
    "agentopsd": "verl.trainer.main_opsd",
}


def build_resume_command(run_dir: Path, method: str, serial_checkpoint: bool = False) -> tuple[list[str], int]:
    if method not in ENTRY:
        raise ValueError(f"Unknown ALFWorld method: {method}")
    run_dir = run_dir.resolve()
    if not run_dir.name.startswith(f"{method}_"):
        raise ValueError(f"{run_dir} does not belong to {method}")
    log_path = run_dir / "train.log"
    if not log_path.is_file():
        raise FileNotFoundError(log_path)

    overrides = None
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if line.startswith(HYDRA_PREFIX):
                overrides = ast.literal_eval(line[len(HYDRA_PREFIX):])
    if not isinstance(overrides, list) or not all(isinstance(arg, str) for arg in overrides):
        raise ValueError(f"Could not read Hydra overrides from {log_path}")

    options = {arg.partition("=")[0]: arg.partition("=")[2] for arg in overrides}
    configured_dir = Path(json.loads(options["trainer.default_local_dir"]))
    if configured_dir.resolve() != run_dir:
        raise ValueError(f"Log belongs to {configured_dir}, not {run_dir}")
    if method == "stepopsd" and "+algorithm.step_opsd.stale_refresh_steps" not in options:
        raise ValueError(f"Not a StepOPSD run: {run_dir}")
    if method == "gigpo" and json.loads(options.get("algorithm.adv_estimator", '""')) != "gigpo":
        raise ValueError(f"Not a GiGPO run: {run_dir}")

    step = int((run_dir / "latest_checkpointed_iteration.txt").read_text().strip())
    if step <= 0 or step >= int(options["trainer.total_training_steps"]):
        raise ValueError(f"Checkpoint step {step} cannot continue this run")
    world_size = int(options["trainer.n_gpus_per_node"]) * int(options["trainer.nnodes"])
    step_dir = run_dir / f"global_step_{step}"
    actor_dir = step_dir / "actor"
    required = [step_dir / "data.pt"]
    required += [actor_dir / f"{kind}_world_size_{world_size}_rank_{rank}.pt"
                 for kind in ("model", "optim", "extra_state")
                 for rank in range(world_size)]
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Incomplete checkpoint:\n" + "\n".join(missing))

    overrides = [arg for arg in overrides if not arg.startswith("trainer.resume_mode=")]
    overrides.append("trainer.resume_mode=auto")
    if serial_checkpoint and not any(arg.startswith("+actor_rollout_ref.actor.checkpoint.serial_rank_saves=") for arg in overrides):
        overrides.append("+actor_rollout_ref.actor.checkpoint.serial_rank_saves=true")
    return [sys.executable, "-m", ENTRY[method], *overrides], step


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=ENTRY)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--serial-checkpoint", action="store_true",
                        help="Serialize each rank's checkpoint shard to reduce concurrent writes")
    args = parser.parse_args(argv)
    command, step = build_resume_command(args.run_dir, args.method, args.serial_checkpoint)
    print(f"Resuming {args.method} from global_step_{step}: {shlex.join(command)}", flush=True)
    if args.dry_run:
        return 0

    from benchmark.alfworld_matrix import execute

    log_path = args.run_dir / f"resume_{datetime.now().strftime('%Y%m%dT%H%M%S')}.log"
    print(f"Resume log: {log_path}", flush=True)
    return execute(ROOT, command, log_path, args.method)


if __name__ == "__main__":
    raise SystemExit(main())
