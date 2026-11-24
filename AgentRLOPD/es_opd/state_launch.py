"""Serial, matched 4B state-routing pilot based on the saved Route launch."""
import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from es_opd.causal import checkpoint_inventory, digest
from es_opd.launch import ROOT, preflight, prepare_data
from es_opd.state_pilot import ARMS, state_config, validate_state_arm, validate_state_source
from es_opd.validation import validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Complete healthy original Qwen3-4B Route checkpoint")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/esopd_state_4b_s0"))
    parser.add_argument("--arm", choices=["all", *ARMS], default="all")
    # The 30-update budget is reused from run_causal_pilot.sh, not a new recipe.
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--report", type=Path, default=Path("analysis/esopd_state_4b_results"))
    parser.add_argument("--print-command", action="store_true", help="Validate source/parameters; no GPU or writes")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("ALFWORLD_DATA", "/gemini/space/sqs1/datasets/alfworld")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from omegaconf import OmegaConf
    source, root = args.source.resolve(), args.output.resolve()
    start, state, inventory = checkpoint_inventory(source)
    saved = OmegaConf.to_container(OmegaConf.load(source.parent / "es_opd_resolved.yaml"), resolve=True)
    validate_state_source(saved, state)
    chosen = list(ARMS) if args.arm == "all" else [args.arm]
    configs = {}
    for arm in chosen:
        cfg = state_config(saved, source, root / arm, arm, start + args.updates, root / "shared")
        validate_state_arm(cfg, saved)
        validate_config(OmegaConf.create(cfg))
        configs[arm] = cfg
        mode = cfg["data"].get("apply_chat_template_kwargs", {}).get("enable_thinking")
        print(f"[{arm}] Qwen3-4B, 8 GPUs, step {start}->{start+args.updates}; "
              f"lr={cfg['actor_rollout_ref']['actor']['optim']['lr']} "
              f"lambda={cfg['algorithm']['es_opd']['coef']} "
              f"entropy_bonus={cfg['actor_rollout_ref']['actor']['entropy_coeff']} think={mode}")
        print(shlex.join([sys.executable, "-u", "-m", "verl.trainer.main_es_opd", "--config-path", str(root / arm),
                          "--config-name", "es_opd_resolved"]), flush=True)
    if args.print_command:
        return
    if chosen != list(ARMS) and "L" not in chosen:
        if any(not (root / "shared" / name).is_file() for name in ("calibration.json", "frozen_probe.pt")):
            raise FileNotFoundError("Run --arm L first (or --arm all); shared frozen diagnostics are not ready")
    preflight(OmegaConf.create(next(iter(configs.values()))), "alfworld")
    prepare_data(OmegaConf.create(next(iter(configs.values()))), "alfworld")
    manifest = dict(schema=1, experiment="esopd_state_4b", source=str(source), source_config=saved,
                    source_config_hash=digest(saved), inventory=inventory, start_step=start,
                    stop_step=start + args.updates, arms=list(ARMS),
                    config_hashes={a: digest(state_config(saved, source, root/a, a, start+args.updates, root/"shared")) for a in ARMS},
                    common_changes=["Exact C: extra no-grad teacher pass in every arm, including L",
                        "Fixed held-out probes; shared min/quantile98 scales fitted on L's FIRST TRAINING rollout",
                        "Final routing after repaired advantages; existing GRPO/optimizer/weight_sum unchanged",
                        "Serial checkpoint saves and retain two; original save/test frequency and LR horizon unchanged"],
                    contrasts=["B1-L: frozen vs batch scales", "B2-B1: hard vs soft membership (same rollout K)",
                               "B3-B2: student-support compatibility C", "B4-B3: outcome-conditioned gap trust",
                               "B4-P: actual vs within-task episode-shuffled outcomes"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Existing matrix has a different source or configuration; choose a new --output")
        for arm in chosen:
            if (root / arm).exists():
                raise FileExistsError(f"Destination exists: {root/arm}; do not overwrite earlier results")
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        for arm in chosen:
            (root / arm).mkdir()
    failures = []
    for arm, cfg in configs.items():
        if checkpoint_inventory(source)[2] != inventory:
            raise RuntimeError("Source checkpoint changed between arms")
        out = root / arm
        OmegaConf.save(OmegaConf.create(cfg), out / "es_opd_resolved.yaml", resolve=True)
        command = [sys.executable, "-u", "-m", "verl.trainer.main_es_opd", "--config-path", str(out), "--config-name", "es_opd_resolved"]
        (out / "launch.json").write_text(json.dumps(dict(command=command, source_config_hash=digest(saved), arm=arm)))
        with (out / "train.log").open("a") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        (out / "exit_status.json").write_text(json.dumps(dict(exit_code=status)))
        print(f"[{arm}] exit={status}", flush=True)
        if status:
            failures.append(arm)
            if arm == "L":
                break  # No shared healthy baseline: do not start unmatched arms.
    from analysis.analyze_esopd_state import export, write_report
    write_report(export(root), args.report, plots=False)
    print(f"Results: {args.report}.json / .txt; plotting: python -m analysis.analyze_esopd_state --input {args.report}.json")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
