"""Compact screenshot-friendly metrics and stage timings; reads v1/v2 logs."""

import argparse
import json
import statistics
from pathlib import Path


def report(folder):
    root = Path(folder)
    rows = {}
    for line in (root / "iteration_metrics.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[int(row["step"])] = row
    rows = [v for _, v in sorted(rows.items())]
    if not rows:
        raise ValueError("No completed iterations")
    print(f"RUN {root.name}: {len(rows)} completed steps")
    vals = [r for r in rows if "val/success_rate" in r]
    if vals:
        best = max(vals, key=lambda r: r["val/success_rate"])
        print(f"BEST step={best['step']} success={100 * best['val/success_rate']:.2f}% "
              f"checkpoint_exists={(root / ('global_step_' + str(best['step'])) / 'actor').is_dir()}")
        print(f"LAST step={vals[-1]['step']} success={100 * vals[-1]['val/success_rate']:.2f}%")
    panel = root / "eval_panel.json"
    if panel.exists():
        data = json.loads(panel.read_text())
        print(f"FIXED PANEL: {data['count']} tasks, seed={data['seed']}, sha256={data['sha256'][:16]}")
    else:
        print("No fixed-panel manifest: scores may use different task samples at each evaluation.")
    print("\nSTAGE                  MEAN_SEC    TOTAL_HOURS")
    for key in ["gen", "old_log_prob", "teacher_forward", "ref", "update_actor", "testing", "save_checkpoint", "step"]:
        values = [float(r["timing_s/" + key]) for r in rows if "timing_s/" + key in r]
        if values:
            print(f"{key:22s} {statistics.mean(values):9.2f} {sum(values) / 3600:12.2f}")
    pure = [float(r["timing_s/step"]) - float(r.get("timing_s/testing", 0)) - float(r.get("timing_s/save_checkpoint", 0))
            for r in rows if "timing_s/step" in r]
    if pure:
        print(f"Train-only step mean (subtract eval/save): {statistics.mean(pure):.2f} sec")
    for key in ("teacher_forward_seconds", "student_forward_seconds"):
        values = [float(r["es_opd/" + key]) for r in rows if "es_opd/" + key in r]
        if values:
            print(f"Distribution substage {key}: {statistics.mean(values):.2f} sec/step")
    print("Substages are nested timings: do not add them to the stage table.")
    print("\nMETRIC                                  FIRST        LAST")
    for key in ["entropy", "active_ratio", "q3_ratio", "q3_negative_gap_ratio", "weight_mean", "coef",
                "teacher_tail_mass", "aux_loss_per_minibatch", "aux_loss_scaled"]:
        available = [r["es_opd/" + key] for r in rows if "es_opd/" + key in r]
        if available:
            print(f"{key:38s} {available[0]:10.4g} {available[-1]:10.4g}")
    print("aux_loss_scaled is a microbatch-averaged contribution, not a complete minibatch loss.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    args = parser.parse_args()
    report(args.folder)
