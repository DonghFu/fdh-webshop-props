"""Qwen3 x seven-method AppWorld adaptation; common envelope, not paper scores.

Optimizer/method adapters reuse the audited ScienceWorld comparison envelope.
Only AppWorld data, horizons, context, skills and simulator/metrics are changed.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex

from benchmark.scienceworld_matrix import (
    METHODS,
    MODELS,
    command as common_command,
    resolve,
    stream_training,
)
from agent_system.appworld_protocol import (
    ENGINE_REVISION,
    ENGINE_VERSION,
    PROTOCOL,
    VERL_AGENT_REVISION,
    sha,
)
from benchmark.scienceworld_io import write_json

ROOT = Path(__file__).resolve().parents[1]


def archive_startup_failure(run, matching, append, retry):
    """Preserve a pre-training failure; never restart a partially trained run."""
    run = Path(run)
    if not (matching and append and retry and (run / "failed.json").is_file()):
        return None
    if (
        (run / "train.log").exists()
        or (run / "completed.json").exists()
        or (run / "latest_checkpointed_iteration.txt").exists()
        or any(run.glob("global_step_*"))
    ):
        return None
    archive = run.parent / ".startup_failures"
    archive.mkdir(exist_ok=True)
    destination = (
        archive
        / f"{run.name}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}_{os.getpid()}"
    )
    run.rename(destination)
    print(f"[appworld] archived pre-training failure: {destination}", flush=True)
    return destination


def validate_checkpoint(path, method, model):
    path = Path(path).resolve()
    if not path.is_dir() or not path.name.startswith("global_step_"):
        raise ValueError("Expected a completed global_step_N checkpoint")
    source = json.loads((path.parent / "launch.json").read_text())
    if (
        source.get("method") != method
        or Path(source.get("model", "")).resolve() != Path(model).resolve()
    ):
        raise ValueError("AppWorld checkpoint method/model mismatch")
    if (
        source.get("protocol") != PROTOCOL
        or source.get("engine_version") != ENGINE_VERSION
    ):
        raise ValueError("Checkpoint belongs to another AppWorld protocol")
    step = int(path.name.removeprefix("global_step_"))
    marker = path.parent / "latest_checkpointed_iteration.txt"
    if not marker.exists() or int(marker.read_text()) < step:
        raise ValueError("Checkpoint has no published completion marker")
    for i in range(8):
        shard = path / "actor" / f"model_world_size_8_rank_{i}.pt"
        if not shard.is_file() or shard.stat().st_size < 1:
            raise FileNotFoundError(shard)
    return path


def command(
    size,
    method,
    output,
    root,
    steps=150,
    stage="full",
    seed=0,
    mode="train",
    eval_split="dev",
    checkpoint=None,
):
    if (
        stage not in ("smoke", "full")
        or mode not in ("train", "eval")
        or eval_split not in ("dev", "test_normal", "test_challenge")
    ):
        raise ValueError("Unsupported AppWorld stage/mode/split")
    if mode == "train" and eval_split != "dev":
        raise ValueError("Training monitors dev; test splits are final evaluation only")
    if checkpoint and mode != "eval":
        raise ValueError("Training methods start independently from base models")
    base = common_command(size, method, output, Path(root).parent, steps, stage, seed)
    options = {
        k: json.loads(v)
        for arg in base[3:]
        for k, v in [arg.split("=", 1)]
        if "env.scienceworld." not in k
    }
    options.update(
        {
            "data.train_files": str(Path(root) / "prepared/train.parquet"),
            "data.val_files": str(
                Path(root)
                / "prepared"
                / ("dev_smoke.parquet" if stage == "smoke" else eval_split + ".parquet")
            ),
            "data.train_batch_size": 8 if stage == "smoke" else 16,
            "data.val_batch_size": 8,
            "data.max_prompt_length": 8192,
            "data.max_response_length": 1024,
            "env.env_name": "appworld",
            "env.history_length": 4,
            "env.max_steps": 50,
            "+env.appworld.root": str(Path(root).resolve()),
            "+env.appworld.pool_file": str(
                Path(output).resolve() / "servers/pool.json"
            ),
            "+env.appworld.experiment_name": Path(output).resolve().parent.name
            + "/"
            + Path(output).resolve().name,
            "+env.appworld.eval_split": eval_split,
            "+env.appworld.eval_limit": 8 if stage == "smoke" else 0,
            "trainer.project_name": "appworld_comparison",
            # Full AppWorld dev sweeps are expensive; keep smoke validation at
            # its only update. The trainer also validates the final step.
            "trainer.test_freq": 1 if stage == "smoke" else 20,
            "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
            "actor_rollout_ref.rollout.val_kwargs.temperature": 0.0,
            "trainer.log_val_generations": 0,
            "algorithm.filter_groups.enable": False,
            "algorithm.gigpo.enable_similarity": False,
        }
    )
    for key in list(options):
        if key.endswith(".skills_dir"):
            options[key] = str(ROOT / "skills/appworld")
    if method == "stepopsd" and stage == "smoke":
        # Its trainer requires checkpoint and stale-teacher cadences to agree.
        # The one-update smoke saves at step 1; full training retains 10/10.
        options["+algorithm.step_opsd.stale_refresh_steps"] = 1
    if mode == "eval":
        options.update({"trainer.val_only": True, "trainer.val_before_train": True})
        if checkpoint:
            options.update(
                {
                    "trainer.resume_mode": "resume_path",
                    "trainer.resume_from_path": str(Path(checkpoint).resolve()),
                }
            )
    return base[:3] + [
        k + "=" + json.dumps(v, separators=(",", ":")) for k, v in options.items()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    p.add_argument("--stage", choices=("smoke", "full"), default="full")
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument(
        "--eval-split", choices=("dev", "test_normal", "test_challenge"), default="dev"
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.getenv("APPWORLD_ROOT", "/gemini/space/sqs1/datasets/appworld")
        ),
    )
    p.add_argument(
        "--server-python",
        type=Path,
        default=Path(
            os.getenv(
                "APPWORLD_SERVER_PYTHON", "/root/miniconda3/envs/appworld/bin/python"
            )
        ),
    )
    p.add_argument(
        "--base-port",
        type=int,
        default=0,
        help="0: OS-assigned free ports; a positive port is preferred with collision fallback",
    )
    p.add_argument("--output-root", type=Path)
    p.add_argument("--append", action="store_true")
    p.add_argument(
        "--retry-startup-failed",
        action="store_true",
        help="With --append, archive matching failed runs only if training never started",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 0 <= a.base_port <= 65535:
        p.error("--base-port must be in 0..65535")
    if a.retry_startup_failed and not a.append:
        p.error("--retry-startup-failed requires --append")
    if len(a.methods) != len(set(a.methods)):
        p.error("Duplicate methods")
    if a.checkpoint and len(a.methods) != 1:
        p.error("A checkpoint belongs to one method")
    if a.stage == "smoke" and a.eval_split != "dev":
        p.error("Smoke uses dev only")
    output = (
        a.output_root
        or ROOT
        / "checkpoints"
        / f"appworld_{a.model}_{a.stage}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    ).resolve()
    commands = [
        (
            m,
            command(
                a.model,
                m,
                output / m,
                a.root,
                a.steps,
                a.stage,
                a.seed,
                a.mode,
                a.eval_split,
                a.checkpoint,
            ),
        )
        for m in a.methods
    ]
    configs = [resolve(cmd) for _, cmd in commands]
    if a.dry_run:
        for _, cmd in commands:
            print(shlex.join(cmd))
        return
    if output.exists() and not a.append:
        raise FileExistsError(f"Use a fresh directory or --append: {output}")
    from benchmark.appworld_data import prepare

    identity = prepare(a.root)
    import torch

    if torch.cuda.device_count() != 8 or any(
        "H100" not in torch.cuda.get_device_name(i) for i in range(8)
    ):
        raise RuntimeError("Use an allocation with eight visible H100 GPUs")
    from benchmark.search_matrix import check_idle_allocation

    check_idle_allocation()
    from omegaconf import OmegaConf
    from benchmark.appworld_servers import ServerPool
    from benchmark.appworld_probe import probe

    output.mkdir(parents=True, exist_ok=True)
    evidence = output / "data_manifest.json"
    if evidence.exists() and json.loads(evidence.read_text()) != identity:
        raise ValueError("AppWorld data changed")
    write_json(evidence, identity)
    model = (
        Path(os.getenv("MODELS_ROOT", "/gemini/space/sqs1/models")) / MODELS[a.model]
    )
    if json.loads((model / "config.json").read_text()).get("model_type") != "qwen3":
        raise ValueError("Expected Qwen3 foundation model")
    if a.checkpoint:
        validate_checkpoint(a.checkpoint, a.methods[0], model)
    for (method, cmd), cfg in zip(commands, configs):
        run = output / method
        if run.exists():
            saved = (
                OmegaConf.load(run / "resolved.yaml")
                if (run / "resolved.yaml").exists()
                else None
            )
            matching = saved is not None and OmegaConf.to_container(
                saved, resolve=True
            ) == OmegaConf.to_container(cfg, resolve=True)
            done = (run / "completed.json").exists() and not (
                run / "failed.json"
            ).exists()
            marker = run / "latest_checkpointed_iteration.txt"
            if a.mode == "train":
                done = (
                    done
                    and marker.exists()
                    and marker.read_text().strip()
                    == str(cfg.trainer.total_training_steps)
                )
            if a.append and matching and done:
                print(f"[appworld] SKIP completed {method}", flush=True)
                continue
            if (
                archive_startup_failure(run, matching, a.append, a.retry_startup_failed)
                is None
            ):
                raise FileExistsError(
                    f"Unfinished or mismatched run; not overwritten: {run}"
                )
        run.mkdir()
        OmegaConf.save(cfg, run / "resolved.yaml", resolve=True)
        if method == "esopd":
            OmegaConf.save(cfg, run / "es_opd_resolved.yaml", resolve=True)
        (run / "launch.sh").write_text(
            "#!/usr/bin/env bash\nset -eo pipefail\ncd "
            + shlex.quote(str(ROOT))
            + "\n"
            + shlex.join(cmd)
            + "\n"
        )
        write_json(
            run / "launch.json",
            dict(
                method=method,
                model=str(model),
                mode=a.mode,
                stage=a.stage,
                command=cmd,
                protocol=PROTOCOL,
                seed=a.seed,
                engine_version=ENGINE_VERSION,
                engine_revision=ENGINE_REVISION,
                verl_agent_revision=VERL_AGENT_REVISION,
                git_commit=os.getenv("APPWORLD_CODE_REVISION"),
                launcher_sha256=sha(Path(__file__)),
            ),
        )
        try:
            # One official server per simultaneously live world; old global
            # appworld_ports file and blanket process-kill script are not used.
            count = (
                cfg.data.train_batch_size * cfg.env.rollout.n + cfg.data.val_batch_size
            )
            with ServerPool(
                a.server_python, a.root, run / "servers", count, a.base_port
            ) as pool:
                runtime_path = output / "runtime_manifest.json"
                if (
                    runtime_path.exists()
                    and json.loads(runtime_path.read_text()) != pool.runtime
                ):
                    raise ValueError(
                        "AppWorld CPU runtime changed across compared methods"
                    )
                write_json(runtime_path, pool.runtime)
                write_json(
                    run / "preflight.json",
                    probe(a.root, pool.urls[:2], run.name + "/preflight"),
                )
                print(
                    f'[appworld] START {a.model}/{method}: {run / "train.log"}',
                    flush=True,
                )
                stream_training(cmd, run)
            if a.mode == "train":
                marker = run / "latest_checkpointed_iteration.txt"
                if not marker.exists() or marker.read_text().strip() != str(
                    cfg.trainer.total_training_steps
                ):
                    raise RuntimeError(
                        "Training exited before the requested checkpoint was published"
                    )
        except BaseException as exc:
            write_json(run / "failed.json", dict(error=str(exc)))
            raise
        write_json(
            run / "completed.json",
            dict(
                method=method,
                mode=a.mode,
                completed_at_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )


if __name__ == "__main__":
    main()
