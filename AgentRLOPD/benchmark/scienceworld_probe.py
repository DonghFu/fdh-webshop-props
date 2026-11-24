"""CPU/JVM preflight for fixed ScienceWorld tasks; no model, Ray or Torch import."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess

from agent_system.scienceworld_protocol import verify_simulator_catalog
from agent_system.scienceworld_simulator import ScienceWorldWorker
from benchmark.scienceworld_io import file_sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def probe(data_root):
    import scienceworld
    import pyarrow.parquet as pq
    from benchmark.scienceworld_data import prepare
    data_root = Path(data_root)
    prepare(data_root, download=False)
    folder = data_root / "scienceworld_agentgym"
    result = {"schema": "scienceworld-preflight-v1", "time_utc": datetime.now(timezone.utc).isoformat(),
              "python": os.sys.executable, "java": subprocess.run(["java", "-version"],
                check=True, capture_output=True, text=True).stderr.strip(),
              "packages": {name: version(name) for name in ("scienceworld", "py4j", "pyarrow")},
              "jars": {str(p): file_sha256(p) for p in Path(scienceworld.__file__).parent.rglob("*.jar")},
              "data": {}, "examples": []}
    for name in ("train", "train_disjoint", "test"):
        result["data"][name] = json.loads((folder / f"{name}.manifest.json").read_text())
    tasks = pq.read_table(folder / "test.parquet", columns=["env_kwargs"]).column(0).to_pylist()
    # One real task from each of the five evaluation categories.
    selected = list({t["category"]: t for t in reversed(tasks)}.values())
    for task in selected:
        worker = ScienceWorldWorker(max_steps=20, reward_mode="score")
        try:
            observation, info = worker.reset(task)
            verify_simulator_catalog(worker.env)
            _, reward, done, after = worker.step("<action>look around</action>")
            result["examples"].append({"task": task, "description": info["task_description"],
                "initial_observation": observation, "initial_score": info["task_score"],
                "after_look_score": after["task_score"], "reward": reward, "done": done,
                "action_valid": after["is_action_valid"]})
        finally:
            worker.close()
    result["simulator_catalog_verified"] = True
    result["gpu_or_training_started"] = False
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.getenv("SCIENCEWORLD_DATA_ROOT", "/gemini/space/sqs1/datasets")))
    p.add_argument("--output", type=Path, default=ROOT / "analysis/scienceworld_preflight.json")
    args = p.parse_args()
    result = probe(args.data_root)
    write_json(args.output, result)
    print(f"[scienceworld] PASS: disjoint2059 / fixed200 / five real JVM tasks; saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
