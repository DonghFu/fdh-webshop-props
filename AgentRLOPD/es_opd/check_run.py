"""Check finished smoke runs; never treat teacher-forward-only logs as success."""

import argparse
import json
import math
from pathlib import Path


def check(folder, minimum_steps=2):
    folder = Path(folder)
    state_files = folder.glob("global_step_*/es_opd_state.json")
    states = {int(p.parent.name.split("_")[-1]): json.loads(p.read_text()) for p in state_files}
    metrics_path = folder / "iteration_metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"No completed iteration metrics at {metrics_path}. Training may have failed during startup "
            f"or may still be running. Read the training stdout/stderr log: {folder / 'train.log'}")
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    # Resume can replay iterations after the last saved checkpoint. Latest row wins.
    steps = {int(row["step"]): row for row in rows}
    if len(steps) < minimum_steps:
        raise ValueError(f"Only {len(steps)} completed iterations; need {minimum_steps}")
    for step, row in steps.items():
        for key, value in row.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"Non-finite metric at step {step}: {key}={value}")
        if "actor/grad_norm" not in row:
            raise ValueError(f"No actor update metric at step {step}")
        if row.get("es_opd/enabled") == 1:
            total = sum(row[f"es_opd/q{i}_ratio"] for i in range(1, 5))
            if abs(total - 1) > 1e-4:
                raise ValueError(f"Quadrant ratios do not sum to one at step {step}")
    latest = int((folder / "latest_checkpointed_iteration.txt").read_text().strip())
    if latest not in states:
        raise ValueError("Latest checkpoint is missing the ES-OPD state")
    state = states[latest]
    cfg = state["config"]
    if cfg["method"] == "es_opd":
        if state["schedule"]["step"] != latest:
            raise ValueError("Entropy scheduler and checkpoint are misaligned")
        if cfg["routing"] == "quadrant" and cfg.get("late_stage_mode", "none") != "route_to_uniform":
            for row in steps.values():
                if row["es_opd/q4_weight"] != 0 or (cfg["q2_weight"] == 0 and row["es_opd/q2_weight"] != 0):
                    raise ValueError("A skipped quadrant has nonzero weight")
    print(f"PASS: {len(steps)} completed iterations, finite actor metrics, checkpoint {latest}.")
    last = steps[max(steps)]
    keys = [k for k in last if k.startswith("validate") or k in {
        "es_opd/active_ratio", "es_opd/coef", "es_opd/teacher_tail_mass", "es_opd/student_tail_mass", "actor/grad_norm"}]
    print(json.dumps({k: last[k] for k in keys}, indent=2, ensure_ascii=False))
    if last.get("es_opd/enabled") == 1 and last.get("es_opd/active_ratio", 0) == 0:
        print("NOTE: Last iteration selected no tokens. Inspect routing thresholds and discrepancy before a full run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--minimum-steps", type=int, default=2)
    args = parser.parse_args()
    try:
        check(args.folder, args.minimum_steps)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"CHECK FAILED: {exc}\n")
