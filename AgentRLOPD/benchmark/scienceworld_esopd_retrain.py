"""Sequential ESOPD pilots on TRAIN holdout, then fresh 150-step full training.

Test scores never enter recipe selection. If neither positive-KD arm beats the
matched zero-KD control, stop and export diagnostics rather than spend another
full run on an unsupported candidate. This is a pilot decision, not a claim of
statistical significance or guaranteed final superiority.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from benchmark.scienceworld_esopd_recipe import PROFILES, SPLIT_VERSION, prepare_pilot
from benchmark.scienceworld_io import file_sha256, write_json
from benchmark.scienceworld_matrix import ROOT, MODELS

ARMS = ("matched_zero", "reference", "delayed_weak")
EVIDENCE_FILES = ("es_opd/core.py", "es_opd/trainer.py", "es_opd/teacher.py", "es_opd/actor.py",
                  "es_opd/scienceworld_audit.py", "verl/workers/actor/dp_actor.py",
                  "benchmark/scienceworld_esopd_recipe.py", "benchmark/scienceworld_matrix.py",
                  "agent_system/scienceworld_simulator.py")


def matrix_command(model, arm, output, data_root, steps, seed, split):
    return [sys.executable, "-u", "-m", "benchmark.scienceworld_matrix", "--model", model,
            "--methods", "esopd", "--stage", "full", "--steps", str(steps), "--seed", str(seed),
            "--esopd-profile", arm, "--data-split", split, "--scienceworld-audit",
            "--data-root", str(data_root), "--output-root", str(output)]


def select_profile(pilot_root, model, seed, steps):
    """Use endpoint dev score only; validate completion and run identities."""
    records, manifests, common_options = {}, [], []
    for arm in ARMS:
        cohort = Path(pilot_root) / arm
        run = cohort / "esopd"
        launch = json.loads((run / "launch.json").read_text())
        if ((run / "failed.json").exists() or not (run / "completed.json").is_file()
                or json.loads((run / "completed.json").read_text()).get("method") != "esopd"
                or (run / "latest_checkpointed_iteration.txt").read_text().strip() != str(steps)):
            raise ValueError(f"Unfinished or failed pilot: {run}")
        if (launch.get("esopd_profile") != arm or launch.get("data_split") != "pilot128"
                or Path(launch["model"]).name != MODELS[model] or launch["seed"] != seed
                or launch["steps"] != steps or launch.get("protocol") != "scienceworld_holdout128_v1"):
            raise ValueError(f"Pilot identity mismatch: {run}")
        # The saved command is the actual command executed by the matrix; do
        # not trust a folder's name as proof of its coefficient/schedule.
        options = {arg.lstrip("+").split("=", 1)[0]: arg.split("=", 1)[1]
                   for arg in launch["command"][3:] if "=" in arg}
        for key, value in PROFILES[arm].items():
            if json.loads(options["algorithm.es_opd." + key]) != value:
                raise ValueError(f"Pilot configuration mismatch: {arm}/{key}")
        excluded = {"trainer.default_local_dir", "trainer.experiment_name",
                    *("algorithm.es_opd." + key for key in PROFILES[arm])}
        common_options.append({key: value for key, value in options.items() if key not in excluded})
        manifests.append(json.loads((cohort / "esopd_pilot.manifest.json").read_text()))
        rows = [json.loads(line) for line in (run / "iteration_metrics.jsonl").read_text().splitlines()]
        if [row["step"] for row in rows] != list(range(1, steps + 1)):
            raise ValueError(f"Missing/duplicate pilot iterations: {run}")
        endpoint = rows[-1]
        score = float(endpoint["val/scienceworld/overall/score"])
        success = float(endpoint["val/scienceworld/overall/success_rate"])
        if not math.isfinite(score) or not math.isfinite(success) or not -100 <= score <= 100 or not 0 <= success <= 1:
            raise ValueError(f"Nonfinite/out-of-range pilot endpoint: {run}")
        records[arm] = dict(score=score, strict_success=success, step=steps, path=str(run),
                            metrics_sha256=file_sha256(run / "iteration_metrics.jsonl"),
                            launch_sha256=file_sha256(run / "launch.json"))
    if any(m != manifests[0] for m in manifests[1:]):
        raise ValueError("Pilot arms did not use the identical train/dev split")
    split = manifests[0]
    if (split.get("version") != SPLIT_VERSION or split.get("train_count") != 1931
            or split.get("dev_count") != 128 or split.get("test_overlap") != 0
            or len(set(split["train_item_ids"])) != 1931 or len(set(split["dev_item_ids"])) != 128
            or set(split["train_item_ids"]) & set(split["dev_item_ids"])):
        raise ValueError("Invalid held-out pilot manifest")
    if any(opts != common_options[0] for opts in common_options[1:]):
        raise ValueError("Pilot arms differ beyond the preregistered coefficient/schedule/output fields")
    # Preregistered tie break: the reference arm comes first. Never search over
    # intermediate checkpoints, final TEST scores, or a zero-KD 'ESOPD winner'.
    best = max(("reference", "delayed_weak"), key=lambda arm: records[arm]["score"])
    selected = best if records[best]["score"] > records["matched_zero"]["score"] + 1e-9 else None
    return dict(rule="highest_positive_KD_final_dev_score_strictly_above_matched_zero_v1",
                selected_profile=selected, model=model, seed=seed, pilot_steps=steps, arms=records,
                warning="One seed, stochastic dev evaluation; this is not statistical proof of superiority",
                split_manifest=manifests[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="4b")
    parser.add_argument("--phase", choices=("all", "pilot", "full"), default="all")
    parser.add_argument("--pilot-root", type=Path, help="For full phase: completed three-arm pilot directory")
    parser.add_argument("--pilot-steps", type=int, default=40)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("SCIENCEWORLD_DATA_ROOT", "/gemini/space/sqs1/datasets")))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.pilot_steps < 40 or args.pilot_steps % 5 or args.steps < 40 or args.steps % 5:
        parser.error("Use budgets >=40 divisible by 5, leaving updates after the 20+10 auxiliary ramp")
    if args.phase == "full" and args.pilot_root is None:
        parser.error("--phase full requires --pilot-root")
    if args.phase != "full" and args.pilot_root is not None:
        parser.error("--pilot-root is only used with --phase full")
    output = (args.output_root or ROOT / "checkpoints" /
              f"scienceworld_esopd_retrain_{args.model}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}").resolve()
    if output.exists():
        raise FileExistsError(f"Recovery workflow requires a fresh directory: {output}")
    pilot_root = args.pilot_root.resolve() if args.pilot_root else output / "pilots"
    pilots = [matrix_command(args.model, arm, pilot_root / arm, args.data_root, args.pilot_steps, args.seed, "pilot128")
              for arm in ARMS]
    if args.dry_run:
        for cmd in pilots if args.phase != "full" else []:
            subprocess.run(cmd + ["--dry-run"], cwd=ROOT, check=True)
        # Show/resolve both possible final configurations. Selection is not
        # fabricated during planning, and no model/data/GPU is accessed.
        if args.phase != "pilot":
            for arm in ("reference", "delayed_weak"):
                cmd = matrix_command(args.model, arm, output / "full", args.data_root, args.steps, args.seed, "official")
                print(f"[plan] Conditional full training if dev selects {arm}", flush=True)
                subprocess.run(cmd + ["--dry-run"], cwd=ROOT, check=True)
        return
    output.mkdir(parents=True)
    source_hashes = {name: file_sha256(ROOT / name) for name in EVIDENCE_FILES}
    if args.phase == "full":
        previous = json.loads((pilot_root.parent / "workflow.json").read_text())
        if (previous.get("source_sha256") != source_hashes or previous.get("profiles") != PROFILES
                or previous.get("model") != args.model or previous.get("seed") != args.seed
                or previous.get("pilot_steps") != args.pilot_steps):
            raise ValueError("Pilot workflow/source identity changed; do not transfer its selection silently")
    write_json(output / "workflow.json", dict(model=args.model, seed=args.seed, phase=args.phase,
               pilot_steps=args.pilot_steps, full_steps=args.steps, profiles=PROFILES,
               pilot_root=str(pilot_root), source_sha256=source_hashes,
               created_utc=datetime.now(timezone.utc).isoformat(), selection_uses_test=False))
    if args.phase != "full":
        manifest = prepare_pilot(args.data_root)
        write_json(output / "pilot_split.json", manifest)
        for arm, cmd in zip(ARMS, pilots):
            print(f"[retrain] PILOT {arm}: {shlex.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
    selection = select_profile(pilot_root, args.model, args.seed, args.pilot_steps)
    write_json(output / "selection.json", selection)
    print(json.dumps({k: v for k, v in selection.items() if k != "split_manifest"},
                     ensure_ascii=False, indent=2), flush=True)
    if args.phase == "pilot":
        return
    selected = selection["selected_profile"]
    if selected is None:
        print("[retrain] STOP: Neither positive-KD recipe beat matched zero-KD on dev. "
              "No full training started; return selection.json and scienceworld_actions.jsonl for diagnosis.", flush=True)
        return
    cmd = matrix_command(args.model, selected, output / "full", args.data_root, args.steps, args.seed, "official")
    print(f"[retrain] FRESH FULL TRAINING {selected}; fixed final checkpoint at step {args.steps}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    write_json(output / "workflow_completed.json", dict(profile=selected, steps=args.steps,
               time_utc=datetime.now(timezone.utc).isoformat(), final_run=str(output / "full/esopd")))


if __name__ == "__main__":
    main()
