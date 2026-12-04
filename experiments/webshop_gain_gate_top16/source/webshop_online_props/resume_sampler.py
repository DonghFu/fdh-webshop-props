import json
from pathlib import Path
import numpy as np

def restore_task_sampler(collector, games, exclusions):
    state = json.loads(Path(__file__).with_name("sampler_plan.json").read_text())
    rng = collector.task_rng
    blocked = set(exclusions)
    for round_ in state:
        n = round_["step"]
        expected = round_["tasks"]
        population = [x for x in games if x not in blocked]
        if n == state[-1]["step"]:
            check = np.random.RandomState()
            check.set_state(rng.get_state())
            if check.choice(population, len(expected), replace=False).tolist() != expected:
                raise RuntimeError(f"Resume task IDs differ from archived step {n}")
            print(f"Verified WebShop task sampler through {n-1}; the 16 task IDs for step {n} match the archive", flush=True)
            break
        draw = rng.choice(population, len(expected), replace=False).tolist()
        for slot, rejected in round_["rejections"]:
            if draw[slot] != rejected:
                raise RuntimeError(f"Unexpected rejected task in step {n} slot {slot}")
            blocked.add(rejected)
            candidates = [x for x in population if x not in blocked and x not in draw]
            draw[slot] = int(rng.choice(candidates, 1, replace=False)[0])
        if draw != expected:
            raise RuntimeError(f"Archived WebShop task draw mismatch at step {n}")
