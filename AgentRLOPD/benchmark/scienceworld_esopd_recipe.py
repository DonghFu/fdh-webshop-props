"""Preregistered recovery candidates, not experimentally proven improvements."""
import hashlib
import json
from pathlib import Path

from agent_system.scienceworld_protocol import SOURCE_FILES
from benchmark.scienceworld_data import load_source, task_rows
from benchmark.scienceworld_io import atomic_target, file_sha256, locked, write_json

PROFILES = {
    "reference": {"coef": .001, "aux_warmup_steps": 0, "aux_ramp_steps": 0},
    # Keep ALL ES-OPD forwards, routes, masks and policy normalization. This is
    # not the historical GRPO launcher and must not be reported as that baseline.
    "matched_zero": {"coef": 0., "aux_warmup_steps": 0, "aux_ramp_steps": 0},
    "delayed_weak": {"coef": .0003, "aux_warmup_steps": 20, "aux_ramp_steps": 10},
}
DEV_COUNTS = dict(measure=34, test_conductivity=53, find=28, chemistry_mix=3, lifespan=10)
SPLIT_VERSION = "scienceworld-train-holdout128-v1"


def partition(train, test):
    """Fixed, stratified held-out TRAIN IDs; no test answers/scores are read."""
    excluded = {task["item_id"] for task in test}
    pool = [task for task in train if task["item_id"] not in excluded]
    if len(pool) != 2059 or len({task["item_id"] for task in pool}) != 2059:
        raise ValueError("Recovery pilots require the pinned 2059 distinct non-test train IDs")
    dev = []
    for category, count in DEV_COUNTS.items():
        candidates = [task for task in pool if task["category"] == category]
        candidates.sort(key=lambda t: hashlib.sha256((SPLIT_VERSION + ":" + t["item_id"]).encode()).hexdigest())
        if len(candidates) <= count:
            raise ValueError(f"Insufficient training tasks for held-out {category}")
        dev.extend(candidates[:count])
    held = {task["item_id"] for task in dev}
    fit = [task for task in pool if task["item_id"] not in held]
    assert len(fit) == 1931 and len(dev) == 128 and not held & excluded
    return fit, dev


def prepare_pilot(data_root):
    """Write new immutable files beside the existing, untouched official files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder = Path(data_root).resolve() / "scienceworld_agentgym"
    folder.mkdir(parents=True, exist_ok=True)
    with locked(folder / "esopd_pilot.lock"):
        tasks = {split: load_source(folder, split) for split in SOURCE_FILES}
        fit, dev = partition(tasks["train"], tasks["test"])
        identity = dict(version=SPLIT_VERSION, source_sha256={k: v[2] for k, v in SOURCE_FILES.items()},
                        train_item_ids=[t["item_id"] for t in fit], dev_item_ids=[t["item_id"] for t in dev],
                        train_count=len(fit), dev_count=len(dev), dev_categories=DEV_COUNTS,
                        test_overlap=0, selection_uses="final_step_dev_score_only")
        payloads = {"esopd_pilot_train": task_rows(fit, "train"),
                    "esopd_pilot_dev": task_rows(dev, "dev")}
        manifest_path = folder / "esopd_pilot.manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())
            if any(saved.get(k) != v for k, v in identity.items()):
                raise ValueError("Existing ESOPD pilot split differs; refusing to overwrite")
            for name in payloads:
                path = folder / f"{name}.parquet"
                if not path.is_file() or file_sha256(path) != saved["parquet_sha256"][name]:
                    raise ValueError(f"Corrupted pilot Parquet: {path}")
            return saved
        # Refuse an interrupted/unmanaged previous preparation rather than
        # accepting unknown rows or overwriting files silently.
        if any((folder / f"{name}.parquet").exists() for name in payloads):
            raise FileExistsError("Pilot Parquet exists without its identity manifest")
        hashes = {}
        for name, rows in payloads.items():
            path = folder / f"{name}.parquet"
            with atomic_target(path) as temporary:
                pq.write_table(pa.Table.from_pylist(rows), temporary)
            hashes[name] = file_sha256(path)
        saved = {**identity, "parquet_sha256": hashes}
        write_json(manifest_path, saved)
        return saved
