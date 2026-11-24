"""One-step method smoke test for Search QA or WebShop on Qwen3-4B/8B.

Run this in a separate GPU allocation from any active training job. Search uses
GPUs 0-3 for training and GPUs 4-7 for its sharded FAISS retriever; WebShop uses 0-3.
The test neither changes training source files nor stops an existing Ray server.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "checkpoints" / "search_webshop_smoke"
WEBSHOP_DATA = ROOT / "agent_system/environments/env_package/webshop/webshop/data"
MODEL_NAMES = {"1.7b": "Qwen3-1.7B", "4b": "Qwen3-4B", "8b": "Qwen3-8B"}
METHODS = ("grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd")
ENTRY = {
    "grpo": "verl.trainer.main_ppo",
    "gigpo": "verl.trainer.main_ppo",
    "rlsd": "verl.trainer.main_rlsd",
    "sdar": "verl.trainer.main_sdar",
    "stepopsd": "verl.trainer.main_step_opsd",
    "agentopsd": "verl.trainer.main_opsd",
}
SKILL_METHODS = {"rlsd", "sdar", "agentopsd"}
RETRIEVER_PYTHON = Path("/root/miniconda3/envs/retriever/bin/python")
RETRIEVER_GPU_DEVICES = "4,5,6,7"
TRAIN_BATCH_SIZE = 4


def model_path(size):
    return Path(os.getenv("MODELS_ROOT", "/gemini/space/sqs1/models")) / MODEL_NAMES[size]


def search_paths():
    data_root = Path(os.getenv("SEARCH_DATA", "/gemini/space/sqs1/datasets/searchR1"))
    processed = Path(os.getenv("SEARCH_PROCESSED", "/gemini/space/sqs1/datasets/searchR1_processed_direct"))
    retriever_model = Path(os.getenv("E5_MODEL", "/gemini/space/sqs1/models/e5-base-v2"))
    return data_root, processed, retriever_model


def retriever_command(data_root, retriever_model, port):
    """Launch the Search example's E5/FAISS GPU retriever on the visible GPU."""
    return [
        str(RETRIEVER_PYTHON), "examples/search/retriever/retrieval_server.py",
        "--index_path", str(data_root / "e5_Flat.index"),
        "--corpus_path", str(data_root / "wiki-18.jsonl"),
        "--topk", "3", "--retriever_name", "e5",
        "--retriever_model", str(retriever_model),
        "--faiss_gpu", "--port", str(port),
    ]


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty file: {path}")


def preflight(task, size, method="sdar"):
    import torch

    expected_env = "verl-agent" if task == "search" else "verl-webshop"
    actual_env = os.getenv("CONDA_DEFAULT_ENV")
    if actual_env != expected_env:
        raise RuntimeError(f"Use conda environment {expected_env}; active={actual_env!r}")

    model = model_path(size)
    require_file(model / "config.json")
    if not list(model.glob("*.safetensors")) and not list(model.glob("*.bin")):
        raise FileNotFoundError(f"No model weights in {model}")
    if method in SKILL_METHODS:
        skill_dir = ROOT / "skills" / task
        if not skill_dir.is_dir():
            raise FileNotFoundError(f"Missing {method} skills: {skill_dir}")

    expected_gpus = 8 if task == "search" else 4
    if torch.cuda.device_count() < expected_gpus:
        raise RuntimeError(f"{task} needs {expected_gpus} visible GPUs; found {torch.cuda.device_count()}")

    if task == "search":
        import pyarrow.parquet as pq

        data_root, processed, retriever_model = search_paths()
        for path in (
            data_root / "e5_Flat.index",
            data_root / "wiki-18.jsonl",
            retriever_model / "config.json",
            RETRIEVER_PYTHON,
        ):
            require_file(path)
        for split in ("train", "test"):
            path = processed / f"{split}.parquet"
            require_file(path)
            metadata = pq.read_metadata(path)
            columns = set(pq.read_schema(path).names)
            required = {"prompt", "env_kwargs", "extra_info"}
            if metadata.num_rows == 0 or not required.issubset(columns):
                raise ValueError(f"Invalid Search {split}: rows={metadata.num_rows}, columns={columns}")
            print(f"Search {split}: {metadata.num_rows} rows, required columns present", flush=True)
    else:
        for filename in ("items_shuffle_1000.json", "items_ins_v2_1000.json"):
            require_file(WEBSHOP_DATA / filename)
        full_files = ("items_shuffle.json", "items_ins_v2.json")
        print(
            "WebShop full-data files present:",
            all((WEBSHOP_DATA / filename).is_file() for filename in full_files),
            "(this smoke trains on the 1000-item data)",
            flush=True,
        )

    print(f"Preflight passed: {method}/{task}/{size}, model={model}", flush=True)


def prepare_webshop_data(output_dir):
    from datasets import Dataset

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True)
    for split in ("train", "test"):
        rows = [
            {
                "data_source": "text",
                "prompt": [{"role": "user", "content": ""}],
                "ability": "agent",
                "extra_info": {"split": split, "index": index},
            }
            for index in range(TRAIN_BATCH_SIZE)
        ]
        Dataset.from_list(rows).to_parquet(str(data_dir / f"{split}.parquet"))
    return data_dir


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_retriever(process, port, log_path, timeout_seconds=600):
    opener = build_opener(ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/retrieve"
    request_data = json.dumps({"query": "Who wrote Pride and Prejudice?", "topk": 1}).encode()
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Retriever exited {process.returncode}; see {log_path}")
        try:
            request = Request(url, data=request_data, headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=15) as response:
                result = json.load(response).get("result")
            if result:
                print(f"Real retrieval passed: {str(result[0])[:200]}", flush=True)
                return url
            last_error = "empty result"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"Retriever not ready after {timeout_seconds}s: {last_error}; see {log_path}")


def training_command(task, size, output_dir, train_file, test_file, search_url=None,
                     method="sdar", diagnose=False):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    command = [
        sys.executable,
        "-m", ENTRY[method],
        "algorithm.adv_estimator=gigpo" if method == "gigpo" else "algorithm.adv_estimator=grpo",
        f"data.train_files={train_file}",
        f"data.val_files={test_file}",
        f"data.train_batch_size={TRAIN_BATCH_SIZE}",
        f"data.val_batch_size={TRAIN_BATCH_SIZE}",
        "data.max_prompt_length=2048",
        f"data.max_response_length={512 if diagnose else 256}",
        "data.filter_overlong_prompts=True",
        "data.truncation=left" if task == "search" else "data.truncation=error",
        "data.return_raw_chat=True",
        "+data.apply_chat_template_kwargs.enable_thinking=False",
        f"actor_rollout_ref.model.path={model_path(size)}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.01",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.4",
        "actor_rollout_ref.rollout.enable_chunked_prefill=False",
        "actor_rollout_ref.rollout.enforce_eager=True",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "algorithm.use_kl_in_reward=False",
        "env.seed=0",
        "env.max_steps=2",
        "env.rollout.n=2",
        "trainer.critic_warmup=0",
        'trainer.logger=["console"]',
        "trainer.project_name=search_webshop_smoke",
        f"trainer.experiment_name={method}_{task}_{size}_s0_smoke",
        "trainer.n_gpus_per_node=4",
        "trainer.nnodes=1",
        "trainer.total_training_steps=1",
        "trainer.total_epochs=1",
        "trainer.save_freq=10" if method == "stepopsd" else "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        "trainer.resume_mode=disable",
        f"trainer.default_local_dir={output_dir}",
    ]
    if diagnose:
        command.append(f"trainer.rollout_data_dir={output_dir / 'rollouts'}")
    if method == "gigpo":
        command.extend(("algorithm.gamma=0.95", "algorithm.gigpo.step_advantage_w=1.0",
                        "algorithm.gigpo.mode=mean_std_norm"))
    elif method == "rlsd":
        command.extend(("+algorithm.rlsd.rlsd_lambda=0.5", "+algorithm.rlsd.warmdown_steps=100",
                        "+algorithm.rlsd.clip_eps=0.2",
                        f"+algorithm.rlsd.skills_dir={ROOT / 'skills' / task}",
                        "+algorithm.rlsd.skill_all=False"))
    elif method == "sdar":
        command.extend(("+algorithm.sdar.sdar_coef=0.01", "+algorithm.sdar.gate_beta=5.0",
                        f"+algorithm.sdar.skills_dir={ROOT / 'skills' / task}",
                        "+algorithm.sdar.skill_all=False"))
    elif method == "stepopsd":
        command.extend(("+algorithm.step_opsd.mix_lambda=0.2",
                        "+algorithm.step_opsd.warmdown_steps=50",
                        "+algorithm.step_opsd.clip_eps=0.2",
                        "+algorithm.step_opsd.stale_refresh_steps=10"))
    elif method == "agentopsd":
        command.extend(("+algorithm.opsd.v0_prior=0.5", "+algorithm.opsd.belief_mult=True",
                        "+algorithm.opsd.mult_lambda=0.5", "+algorithm.opsd.granularity=turn",
                        "+algorithm.opsd.signed=True",
                        f"+algorithm.opsd.skills_dir={ROOT / 'skills' / task}",
                        "+algorithm.opsd.skill_all=False"))
    if task == "search":
        command.extend((
            "env.env_name=search",
            "env.history_length=4",
            f"env.search.search_url={search_url or 'http://127.0.0.1:8000/retrieve'}",
        ))
    else:
        command.extend((
            "env.env_name=Webshop",
            "env.webshop.use_small=True",
            "env.resources_per_worker.num_cpus=0.5",
        ))
    return command


def stream_training(command, output_dir, diagnose=False):
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    environment["NO_PROXY"] = "127.0.0.1,localhost"
    environment["no_proxy"] = environment["NO_PROXY"]
    environment["PYTHONPATH"] = str(ROOT) + (":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    log_path = output_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        status = process.wait()
    if status:
        raise RuntimeError(f"Training exited {status}; see {log_path}")
    label = "DIAGNOSTIC TRAINING FINISHED" if diagnose else "SMOKE PASSED"
    print(f"{label}; log: {log_path}", flush=True)


def report_diagnostic(output_dir):
    path = output_dir / "rollouts" / "1.jsonl"
    if not path.is_file():
        raise RuntimeError(f"Diagnostic rollout dump missing: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    train_log = (output_dir / "train.log").read_text(encoding="utf-8")
    for metric in ("episode/valid_action_ratio", "response_length/clip_ratio"):
        values = re.findall(re.escape(metric) + r":([0-9.]+)", train_log)
        print(f"{metric}: {values[-1] if values else 'not logged'}", flush=True)
    print(f"Diagnostic generated responses: {len(records)}", flush=True)
    for index, record in enumerate(records[:4]):
        response = record["output"]
        print(f"Response {index + 1}: {response[:3000]!r}", flush=True)
    print(f"Full diagnostic responses: {path}", flush=True)


def run(task, size, preflight_only=False, dry_run=False, method="sdar", diagnose=False):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = "diagnostic_" if diagnose else ""
    output_dir = OUTPUT_ROOT / f"{prefix}{method}_{task}_{size}_s0_{stamp}_{os.getpid()}"
    if dry_run:
        data_dir = search_paths()[1] if task == "search" else output_dir / "data"
        for arg in training_command(task, size, output_dir, data_dir / "train.parquet",
                                    data_dir / "test.parquet", method=method, diagnose=diagnose):
            print(arg)
        return

    preflight(task, size, method)
    if preflight_only:
        return

    output_dir.mkdir(parents=True)
    retriever = None
    try:
        if task == "search":
            data_root, processed, retriever_model = search_paths()
            port = available_port()
            retriever_log_path = output_dir / "retriever.log"
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = RETRIEVER_GPU_DEVICES
            environment["NO_PROXY"] = "127.0.0.1,localhost"
            environment["no_proxy"] = environment["NO_PROXY"]
            with retriever_log_path.open("w", encoding="utf-8") as log:
                retriever = subprocess.Popen(
                    retriever_command(data_root, retriever_model, port),
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                )
                search_url = wait_for_retriever(retriever, port, retriever_log_path)
            data_dir = processed
        else:
            search_url = None
            data_dir = prepare_webshop_data(output_dir)

        command = training_command(task, size, output_dir,
                                   data_dir / "train.parquet", data_dir / "test.parquet", search_url,
                                   method, diagnose)
        print("Training command:", " ".join(command), flush=True)
        stream_training(command, output_dir, diagnose)
        if diagnose:
            report_diagnostic(output_dir)
            return
        (output_dir / "completed.json").write_text(
            json.dumps({"method": method, "task": task, "model": size,
                        "stage": "smoke", "status": "completed"}, indent=2) + "\n")
    finally:
        if retriever is not None and retriever.poll() is None:
            retriever.terminate()
            try:
                retriever.wait(timeout=10)
            except subprocess.TimeoutExpired:
                retriever.kill()
                retriever.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("search", "webshop"))
    parser.add_argument("--model", required=True, choices=tuple(MODEL_NAMES))
    parser.add_argument("--method", choices=METHODS, default="sdar")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--diagnose", action="store_true",
                        help="Use 512 response tokens and print generated samples without a completion marker")
    args = parser.parse_args()
    run(args.task, args.model, args.preflight_only, args.dry_run, args.method, args.diagnose)


if __name__ == "__main__":
    main()
