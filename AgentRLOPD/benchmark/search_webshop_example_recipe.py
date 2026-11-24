"""Read Search/WebShop trainer arguments from the repository's example scripts.

The example scripts target smaller or different model families and fixed local
paths. Keep their method settings as the source of truth, changing only paths,
the requested run identity/budget, and memory settings needed by Qwen3-4B/8B.
StepOPSD and AgentOPSD have no matching scripts in examples; they use the SDAR
Qwen3 environment recipe with their own trainer entry point and algorithm keys.
"""

from pathlib import Path
import re
import shlex
import sys

from benchmark.search_webshop_smoke import ENTRY, ROOT, model_path, training_command


EXAMPLE_SCRIPTS = {
    "search": {
        "grpo": "examples/grpo_trainer/run_search_qwen3_1b.sh",
        "gigpo": "examples/gigpo_trainer/run_search.sh",
        "rlsd": "examples/rlsd_trainer/run_search_qwen3.sh",
        "sdar": "examples/sdar_trainer/run_search_qwen3.sh",
    },
    "webshop": {
        "grpo": "examples/grpo_trainer/run_webshop_qwen3_1b.sh",
        "gigpo": "examples/gigpo_trainer/run_webshop_qwen3.sh",
        "rlsd": "examples/rlsd_trainer/run_webshop_qwen3.sh",
        "sdar": "examples/sdar_trainer/run_webshop_qwen3.sh",
    },
}


def _example_command(task, method, source_path=None):
    source_method = method if method in EXAMPLE_SCRIPTS[task] else "sdar"
    path = ROOT / (source_path or EXAMPLE_SCRIPTS[task][source_method])
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(index for index, line in enumerate(lines)
                 if re.match(r"\s*python3? -m verl\.trainer\.", line))

    variables = {}
    for line in lines[:start]:
        match = re.match(r"\s*([A-Za-z_]\w*)=(.*)", line)
        if match:
            words = shlex.split(match.group(2), comments=True)
            if len(words) == 1 and "$" not in words[0]:
                variables[match.group(1)] = words[0]

    tokens = []
    for line in lines[start:]:
        continued = line.rstrip().endswith("\\")
        tokens.extend(shlex.split(line.strip().removesuffix("\\").strip()))
        if not continued:
            break
    if tokens[:2] != ["python3", "-m"] or not tokens[2].startswith("verl.trainer."):
        raise ValueError(f"Unsupported example command in {path}")
    return path, variables, [sys.executable, "-m", tokens[2]], [arg for arg in tokens[3:] if arg != "$@"]


def example_training_command(task, size, method, output_dir, train_file, test_file, search_url=None):
    path, variables, prefix, args = _example_command(task, method)
    overrides = {
        "data.train_files": str(train_file),
        "data.val_files": str(test_file),
        "+data.apply_chat_template_kwargs.enable_thinking": "False",
        "actor_rollout_ref.model.path": str(model_path(size)),
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": "1",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": "1",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": "1",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": "2",
        "actor_rollout_ref.rollout.gpu_memory_utilization": "0.4",
        "actor_rollout_ref.rollout.enforce_eager": "True",
        "actor_rollout_ref.rollout.free_cache_engine": "True",
        "trainer.logger": '["console"]',
        "trainer.project_name": f"{task}_comparison",
        "trainer.experiment_name": f"{method}_{task}_{size}_s0_full",
        "trainer.n_gpus_per_node": "4",
        "trainer.nnodes": "1",
        "trainer.save_freq": "10",
        "trainer.total_training_steps": "150",
        "trainer.ray_wait_register_center_timeout": "600",
        "trainer.resume_mode": "disable",
        "trainer.default_local_dir": str(output_dir),
    }
    if task == "search":
        overrides["env.search.search_url"] = search_url or "http://127.0.0.1:8000/retrieve"
        overrides["+env.search.max_workers"] = "8"
    else:
        overrides["env.webshop.use_small"] = "False"

    if method in {"stepopsd", "agentopsd"}:
        prefix[2] = ENTRY[method]
        args = [arg for arg in args if not arg.startswith("+algorithm.sdar.")]
        custom_prefix = "+algorithm.step_opsd." if method == "stepopsd" else "+algorithm.opsd."
        custom = training_command(task, size, output_dir, train_file, test_file,
                                  search_url=search_url, method=method)
        args.extend(arg for arg in custom if arg.startswith(custom_prefix))

    result = []
    seen = set()
    for arg in args:
        key, sep, value = arg.partition("=")
        if not sep:
            raise ValueError(f"Unexpected argument {arg!r} in {path}")
        if key in overrides:
            value = overrides[key]
        else:
            value = re.sub(r"\$([A-Za-z_]\w*)",
                           lambda match: variables[match.group(1)], value)
        result.append(f"{key}={value}")
        seen.add(key)
    result.extend(f"{key}={value}" for key, value in overrides.items() if key not in seen)
    return prefix + result
