"""Summarize completed ALFWorld comparison runs from saved logs."""

import json
import re
from pathlib import Path

from benchmark.alfworld_matrix import ROOT


SCORE = re.compile(r"['\"]val/success_rate['\"]\s*:\s*(?:np\.float\d+\()?([0-9]+(?:\.[0-9]+)?)")


def summarize(folder):
    meta = json.loads((folder / "completed.json").read_text())
    panel = json.loads((folder / "eval_panel.json").read_text())
    log = (folder / "train.log").read_text(errors="replace")
    scores = [float(value) for value in SCORE.findall(log)]
    return {**meta, "recipe": meta.get("recipe", "legacy_custom_matrix"),
            "panel_sha256": panel["sha256"],
            "best_success_pct": 100 * max(scores) if scores else None,
            "last_success_pct": 100 * scores[-1] if scores else None,
            "validations": len(scores)}


def main():
    base = ROOT / "checkpoints" / "alfworld_comparison"
    rows = [summarize(folder) for folder in sorted(base.iterdir())
            if folder.is_dir() and (folder / "completed.json").is_file()]
    panel_by_stage = {}
    for row in rows:
        old = panel_by_stage.setdefault(row["stage"], row["panel_sha256"])
        if old != row["panel_sha256"]:
            raise RuntimeError(f"Different validation panels in {row['stage']} runs")
    output = base / "summary.tsv"
    with output.open("w") as file:
        columns = ("method", "model", "stage", "seed", "recipe", "best_success_pct", "last_success_pct",
                   "validations", "panel_sha256")
        file.write("\t".join(columns) + "\n")
        for row in rows:
            file.write("\t".join("-" if row[key] is None else str(row[key]) for key in columns) + "\n")
    print(output.read_text(), end="")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
