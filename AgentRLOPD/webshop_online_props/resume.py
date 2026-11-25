"""Resume a WebShop production run with an explicit training task exclusion."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile

from omegaconf import OmegaConf


def rollout_tasks(c, step):
    root = c / "props_rollouts" / f"iteration_{step:04d}"
    slots = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = [json.loads(f.read_text()) for f in folder.glob("*_base_*.json")]
        ids = {int(d["gamefile"]) for d in rows}
        if len(rows) != 4 or len(ids) != 1:
            raise ValueError(f"Incomplete Base trajectories in {folder}")
        slots.append(ids.pop())
    if len(slots) != 16 or len(set(slots)) != 16:
        raise ValueError(f"Expected 16 distinct training tasks for step {step}")
    return slots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--checkpoint", type=int, required=True)
    p.add_argument("--exclude-step", type=int, required=True)
    p.add_argument("--attempt", required=True)
    a = p.parse_args()
    run = a.run.resolve()
    c = run / "checkpoints"
    checkpoint = c / f"global_step_{a.checkpoint}"
    with open("/tmp/webshop-online-props-gpu-0-3.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True).splitlines()
        if len(memory) != 4 or any(int(x) > 1024 for x in memory):
            raise RuntimeError(f"Expected four idle GPUs, found {memory}")
        assert int((c / "latest_checkpointed_iteration.txt").read_text()) == a.checkpoint
        assert json.loads((checkpoint / "checkpoint_complete.json").read_text())["global_step"] == a.checkpoint
        required = [checkpoint / name for name in ("data.pt", "es_opd_state.json")]
        required += [checkpoint / "actor" / f"{part}_world_size_4_rank_{rank}.pt"
                     for rank in range(4) for part in ("model", "optim", "extra_state")]
        if not all(x.is_file() and x.stat().st_size for x in required):
            raise RuntimeError("Checkpoint is incomplete")
        excluded = sorted(rollout_tasks(c, a.exclude_step))
        panel = (run / "eval_panel.json").read_bytes()
        if set(excluded) & set(json.loads(panel)["task_ids"]):
            raise RuntimeError("An excluded training task appears in the held-out panel")
        replay = [rollout_tasks(c, i) for i in range(1, a.checkpoint + 1)]
        cfg = OmegaConf.load(run / "resolved.yaml")
        cfg.trainer.resume_mode = "resume_path"
        cfg.trainer.resume_from_path = str(checkpoint)
        cfg.trainer.val_before_train = False
        cfg.ray_init._temp_dir = tempfile.mkdtemp(prefix="wprops-resume-", dir="/tmp")
        cfg.algorithm.props.resume_task_draws = replay
        cfg.algorithm.props.excluded_task_ids = excluded
        attempt = run / "attempts" / a.attempt
        old = attempt / "superseded"
        old.mkdir(parents=True, exist_ok=False)
        (attempt / "prior_eval_panel.json").write_bytes(panel)
        (run / "excluded_train_tasks.json").write_text(
            json.dumps(dict(source_step=a.exclude_step, task_ids=excluded), indent=2) + "\n")
        OmegaConf.save(cfg, attempt / "resolved.yaml", resolve=True)

        metric = c / "iteration_metrics.jsonl"
        lines = metric.read_text().splitlines()
        kept = [line for line in lines if json.loads(line)["step"] <= a.checkpoint]
        if not kept or json.loads(kept[-1])["step"] != a.checkpoint:
            raise RuntimeError("Checkpoint step is missing from training history")
        (old / metric.name).write_text("\n".join(lines) + "\n")
        pending = metric.with_suffix(".tmp")
        pending.write_text("\n".join(kept) + "\n")
        pending.replace(metric)
        for folder in (c / "props_rollouts", c / "props" / "online_skills", run / "rollouts"):
            if not folder.is_dir():
                continue
            archive = old / folder.relative_to(run)
            for path in folder.iterdir():
                step = path.stem.removeprefix("iteration_")
                if step.isdecimal() and int(step) > a.checkpoint:
                    archive.mkdir(parents=True, exist_ok=True)
                    path.rename(archive / path.name)
        for path in (c / "sampling_progress.json", c / "teacher_api_calls.jsonl",
                     Path(str(run) + ".log"), Path(str(run) + ".exit")):
            if path.exists():
                path.rename(old / path.name)
        print(f"Resuming checkpoint {a.checkpoint}; excluded {len(excluded)} task IDs: {excluded}", flush=True)
        from verl.trainer.main_sdar import run_sdar
        import ray
        try:
            run_sdar(cfg)
        finally:
            ray.shutdown()


if __name__ == "__main__":
    main()
