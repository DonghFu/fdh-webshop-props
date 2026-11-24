"""Define a fixed validation panel with no matching training instructions."""
import hashlib
import json
import unicodedata

import numpy as np


def goal_key(goal):
    value = unicodedata.normalize("NFKC", goal["instruction_text"]).casefold()
    return " ".join(value.split())


def split_goals(goals):
    keys = [goal_key(goal) for goal in goals]
    heldout = {}
    for index, key in enumerate(keys[:500]):
        heldout.setdefault(key, index)
    train = tuple(index for index, key in enumerate(keys[500:], 500) if key not in heldout)
    digest = hashlib.sha256(json.dumps(keys, ensure_ascii=False).encode()).hexdigest()
    return train, tuple(heldout.values()), digest


def install_fixed_panel(train, validation, manifest, size):
    if not (train.goal_fingerprint == validation.goal_fingerprint == manifest["goal_fingerprint"]):
        raise ValueError("Fixed WebShop panel fingerprint does not match the current goal order")
    ids = manifest["task_ids"]
    if len(ids) != size or len(set(ids)) != size:
        raise ValueError(f"Fixed WebShop panel must contain {size} distinct task IDs")
    if not set(ids).issubset(validation.goal_idxs) or set(ids).intersection(train.goal_idxs):
        raise ValueError("Fixed WebShop panel contains an ID outside the held-out split")
    if manifest["train_task_count"] != len(train.goal_idxs) or manifest["heldout_task_count"] != len(validation.goal_idxs):
        raise ValueError("Fixed WebShop panel split sizes differ from the current catalog")
    validation._fixed_eval_ids = list(ids)


def configure_panel(train, validation, output, size):
    if train.goal_fingerprint != validation.goal_fingerprint:
        raise RuntimeError("Training and validation generated different ordered WebShop goals")
    panel = np.random.RandomState(1000).choice(validation.goal_idxs, size=size, replace=False).tolist()
    if len(set(panel)) != size or set(panel).intersection(train.goal_idxs):
        raise RuntimeError("WebShop validation panel overlaps training")
    validation._fixed_eval_ids = panel
    manifest = {
        "task_ids": panel, "goal_fingerprint": train.goal_fingerprint,
        "train_task_count": len(train.goal_idxs), "heldout_task_count": len(validation.goal_idxs),
        "goal_order_seed": 0, "panel_seed": 1000,
    }
    (output / "eval_panel.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Fixed WebShop panel: {len(panel)} held-out tasks; {len(train.goal_idxs)} train tasks", flush=True)
