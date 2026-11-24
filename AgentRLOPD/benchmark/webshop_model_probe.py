"""Diagnose pretrained Qwen3-8B files, direct inference and FSDP/vLLM sync.

files: stdlib CPU-only SHA256 audit against pinned official shards.
suite: requires two idle GPUs; runs each inference stage in a separate process.
No optimizer update, WebShop environment, checkpoint load, package install or
Ray server is involved. GPU stages are server tests, not locally verified runs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmark/model_manifests/qwen3_8b.json"
PROBES = (
    ("capital", "What is the capital of France? Reply with the city name only.", "Paris"),
    ("arithmetic", "What is 2 + 2? Reply with the number only.", "4"),
    ("webshop", "You are an expert autonomous agent operating in the WebShop e-commerce environment.\n"
     "Your task is to: Find a red cotton t-shirt priced below 30 dollars.\n"
     "Your current observation is: 'Search'.\n"
     "Your admissible actions are: ['search[<your query>]', 'click[search]'].\n"
     "Take one action. Present it within <action> </action> tags.", "<action>"),
)


def check_outputs(samples):
    outputs = {sample["name"]: sample["output"].strip() for sample in samples}
    checks = {"capital": outputs.get("capital") == "Paris", "arithmetic": outputs.get("arithmetic") == "4",
              "webshop_action": bool(re.search(r"<action>\s*search\[[^\]]+\]\s*</action>", outputs.get("webshop", ""), re.I))}
    return {"checks": checks, "passed": all(checks.values())}


def shutdown_engine(llm):
    """Close this probe's engine before destroying its distributed groups."""
    engine = llm.llm_engine
    core = getattr(engine, "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        core.shutdown()
    else:
        executor = getattr(engine, "model_executor", None)
        if executor is not None and hasattr(executor, "shutdown"):
            executor.shutdown()


def finish_hybrid_process(args, result, torch, llm, cleanup):
    """Finish only this one-shot torchrun probe, preserving failure statuses.

    With torch 2.6/vLLM 0.8.2, sleep-mode MemPool destructors can crash in
    Py_FinalizeEx even after engine/distributed cleanup. Keep worker objects
    alive and exit this owned process after writing evidence and closing groups.
    This does not change training shutdown or treat a cleanup failure as success.
    """
    if "RANK" not in os.environ or "LOCAL_RANK" not in os.environ:
        raise RuntimeError("isolated hybrid exit requires a torchrun child process")
    torch.cuda.synchronize()
    passed = torch.tensor([int(result["quality"]["passed"])], device="cuda", dtype=torch.int32)
    torch.distributed.all_reduce(passed, op=torch.distributed.ReduceOp.MIN)
    all_passed = bool(passed.item())
    torch.distributed.barrier()
    shutdown_engine(llm)
    cleanup(shutdown_ray=False)
    code = 0 if all_passed else 1
    write_result(args, f"hybrid_exit_rank{result['rank']}", {
        "rank": result["rank"], "all_rank_quality_passed": all_passed,
        "cleanup_completed": True, "exit_code": code,
        "exit_policy": "os._exit_after_quality_check_and_explicit_cleanup",
        "limitation": "Python/CUDA MemPool finalizers are bypassed in this isolated probe only",
    })
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def write_result(args, stage, result):
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{stage}.json"
    result = {"stage": stage, "model": str(args.model.resolve()),
              "time_utc": datetime.now(timezone.utc).isoformat(), **result}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"[probe] {stage}: {path}", flush=True)
    return result


def shard_header(path):
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("truncated safetensors length")
        length = struct.unpack("<Q", raw)[0]
        if length > 16 * 1024 * 1024 or length + 8 > path.stat().st_size:
            raise ValueError("invalid safetensors header size")
        return json.loads(stream.read(length))


def audit_files(model, manifest):
    records, heads = [], {}
    expected = manifest.get("expected_config", {})
    config = json.loads((model / "config.json").read_text()) if (model / "config.json").is_file() else {}
    differences = {k: {"expected": v, "actual": config.get(k)} for k, v in expected.items() if config.get(k) != v}
    for item in manifest["files"]:
        name = item["name"]
        if Path(name).name != name:
            raise ValueError("manifest shard name must be a basename")
        path = model / name
        record = {"name": name, "expected_size": item["size"], "expected_sha256": item["sha256"]}
        if not path.is_file():
            record["status"] = "missing"
        else:
            record["size"] = path.stat().st_size
            print(f"[files] SHA256 {name} ({record['size'] / 1024**3:.2f} GiB)", flush=True)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            record["sha256"] = digest.hexdigest()
            record["status"] = "match" if record["size"] == item["size"] and record["sha256"] == item["sha256"] else "different"
            try:
                header = shard_header(path)
                record["tensor_count"] = len(header) - int("__metadata__" in header)
                for key in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
                    if key in header:
                        heads[key] = {"file": name, "dtype": header[key]["dtype"], "shape": header[key]["shape"]}
            except (ValueError, KeyError, UnicodeDecodeError) as exc:
                record["header_error"] = str(exc)
                record["status"] = "invalid_header"
        records.append(record)
    return {"official_repo": manifest["repo"], "official_revision": manifest["revision"],
            "official_source": manifest["source"], "shards": records, "key_tensors": heads,
            "model_config": config, "config_differences": differences,
            "config_fields_match": not differences if expected else None,
            "all_official_shards_match": all(r["status"] == "match" for r in records),
            "meaning": "different means not byte-identical to pinned official weights; not necessarily file corruption"}


def formatted_prompts(tokenizer):
    return [tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for _, prompt, _ in PROBES]


def hf_probe(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, loading = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="eager", device_map={"": "cuda:0"}, output_loading_info=True)
    model.eval()
    records = []
    for (name, _, target), prompt in zip(PROBES, formatted_prompts(tokenizer)):
        batch = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        first_id = tokenizer.encode(target, add_special_tokens=False)[0]
        with torch.inference_mode():
            logits = model(**batch, logits_to_keep=1).logits[0, -1].float()
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Non-finite pretrained HF logits on {name}")
            logp = logits.log_softmax(-1)
            entropy = -(logp.exp() * logp).sum()
            out = model.generate(**batch, generation_config=GenerationConfig(
                do_sample=False, max_new_tokens=args.tokens, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id))
        ids = out[0, batch["input_ids"].shape[1]:].cpu().tolist()
        records.append({"name": name, "prompt": prompt, "prompt_token_ids": batch["input_ids"][0].cpu().tolist(),
                        "output": tokenizer.decode(ids, skip_special_tokens=True), "output_token_ids": ids,
                        "first_token_entropy": float(entropy), "target_first_id": first_id,
                        "target_first_logp": float(logp[first_id]), "logits_finite": bool(torch.isfinite(logits).all())})
        print(f"[HF] {name}: {records[-1]['output']!r}", flush=True)
    return {"loading_info": loading, "samples": records, "attention": "eager", "updates": 0,
            "model_class": type(model).__name__, "model_source": inspect.getfile(type(model)),
            "tie_word_embeddings": model.config.tie_word_embeddings}


def vllm_probe(args):
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from verl.utils.vllm_compat import configure_lm_head_compat

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = formatted_prompts(tokenizer)
    compat_kwargs = configure_lm_head_compat(AutoConfig.from_pretrained(args.model, local_files_only=True), {})
    llm = LLM(model=str(args.model), load_format="safetensors", tensor_parallel_size=args.tp,
              dtype="bfloat16", enforce_eager=True, max_model_len=2048,
              max_num_seqs=8, gpu_memory_utilization=0.35, disable_custom_all_reduce=True,
              enable_prefix_caching=True, seed=0, **compat_kwargs)
    records = []
    for (name, _, _), prompt, output in zip(PROBES, prompts, llm.generate(
            prompts, SamplingParams(temperature=0, top_p=1, top_k=-1, max_tokens=args.tokens), use_tqdm=False)):
        result = output.outputs[0]
        records.append({"name": name, "prompt": prompt, "output": result.text,
                        "output_token_ids": list(result.token_ids), "finish_reason": result.finish_reason})
        print(f"[vLLM TP{args.tp}] {name}: {result.text!r}", flush=True)
    result = {"samples": records, "load_format": "safetensors", "updates": 0,
              "llm_source": inspect.getfile(LLM), "quality": check_outputs(records)}
    write_result(args, f"vllm_tp{args.tp}", result)
    shutdown_engine(llm)
    return result


def hybrid_probe(args):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # Standalone torchrun worker: no Ray register center or server required.
    os.environ.pop("WG_PREFIX", None)
    for variable in ("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "RAY_EXPERIMENTAL_NOSET_GPU_VISIBLE_DEVICES"):
        os.environ.pop(variable, None)
    cfg = OmegaConf.load(args.config).actor_rollout_ref
    cfg.model.path = str(args.model)
    cfg.actor.optim.total_training_steps = 1
    cfg.actor.use_torch_compile = False
    cfg.rollout.n = 1
    cfg.rollout.prompt_length = 2048
    cfg.rollout.response_length = args.tokens
    cfg.rollout.max_model_len = 2048
    cfg.rollout.max_num_seqs = 8
    cfg.rollout.gpu_memory_utilization = 0.35
    cfg.rollout.log_prob_micro_batch_size_per_gpu = 1
    # Preserve model/meta initialization, FSDP, remove-padding, loader, TP, eager
    # and sleep/wake settings from the real run. Never call update_actor.
    worker = ActorRolloutRefWorker(cfg, role="actor_rollout")
    worker.init_model()
    tokenizer = worker.tokenizer
    tokenizer.padding_side = "left"
    texts = formatted_prompts(tokenizer)
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    prompt_ids, prompt_mask = batch["input_ids"], batch["attention_mask"]
    targets = torch.tensor([[tokenizer.encode(target, add_special_tokens=False)[0]] for _, _, target in PROBES])
    candidate_mask = torch.cat((prompt_mask, torch.ones_like(targets)), dim=1)
    candidates = DataProto.from_dict(tensors={"input_ids": torch.cat((prompt_ids, targets), dim=1),
        "attention_mask": candidate_mask, "position_ids": compute_position_id_with_mask(candidate_mask), "responses": targets})
    likelihood = worker.compute_log_prob(candidates)
    generations = []
    for cycle in (1, 2):
        raw_ids = np.empty(len(texts), dtype=object)
        raw_ids[:] = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
        data = DataProto.from_dict(tensors={"input_ids": prompt_ids, "attention_mask": prompt_mask,
            "position_ids": compute_position_id_with_mask(prompt_mask)}, non_tensors={"raw_prompt_ids": raw_ids},
            meta_info={"do_sample": False, "validate": True})
        result = worker.generate_sequences(data)
        generations.append({"sync_cycle": cycle, "samples": [
            {"name": PROBES[i][0], "output": tokenizer.decode(ids, skip_special_tokens=True), "output_token_ids": ids.tolist()}
            for i, ids in enumerate(result.batch["responses"].cpu())]})
    rank = torch.distributed.get_rank()
    records = [{"name": name, "target_first_id": int(targets[i, 0]),
                "target_first_logp": float(likelihood.batch["old_log_probs"][i, 0]),
                "first_token_entropy": float(likelihood.batch["entropys"][i, 0])}
               for i, (name, _, _) in enumerate(PROBES)]
    quality = [check_outputs(cycle["samples"]) for cycle in generations]
    result = {"actor_first_token": records, "generations": generations, "rank": rank,
              "quality": {"cycles": quality, "passed": all(q["passed"] for q in quality)},
              "world_size": torch.distributed.get_world_size(), "source_config": str(args.config),
              "worker_source": inspect.getfile(ActorRolloutRefWorker),
              "tie_word_embeddings": worker.actor_model_config.tie_word_embeddings, "updates": 0,
              "note": "two-rank isolation probe; not an eight-rank training-quality validation"}
    write_result(args, f"hybrid_rank{rank}", result)
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    finish_hybrid_process(args, result, torch, worker.rollout.inference_engine, cleanup_dist_env_and_memory)


def idle_gpu_check(gpus):
    if len(gpus.split(",")) != 2 or len(set(gpus.split(","))) != 2:
        raise ValueError("suite requires exactly two distinct allocated GPU identifiers")
    query = subprocess.run(["nvidia-smi", "-i", gpus, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10, check=True)
    lines = query.stdout.strip().splitlines()
    if len(lines) != 2 or any(int(line.split(",")[1]) > 1024 for line in lines):
        raise RuntimeError("Selected GPUs are occupied; use an idle allocation. No process was stopped. " + query.stdout.strip())
    return lines


def suite(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob("vllm_tp*.json")) or any(args.output.glob("hybrid_rank*.json")) or (args.output / "hf.json").exists():
        raise FileExistsError("Inference results already exist; use a new --output directory to preserve evidence")
    idle = idle_gpu_check(args.gpus)
    if args.stage != "verify-fix":
        audited = write_result(args, "files", audit_files(args.model, json.loads(MANIFEST.read_text())))
        if not audited["all_official_shards_match"] or audited["config_fields_match"] is False:
            raise RuntimeError("Weights/config differ from the pinned official model; inspect files.json before GPU tests.")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, VLLM_ATTENTION_BACKEND="FLASH_ATTN",
               VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    stages = []
    plan = [("vllm", 1), ("vllm", 2), ("hybrid", 2)]
    if args.stage != "verify-fix":
        plan.insert(0, ("hf", 1))
    for stage, tp in plan:
        label = f"vllm_tp{tp}" if stage == "vllm" else stage
        if stage == "hybrid" and args.config is None:
            stages.append({"stage": label, "status": "skipped", "reason": "--config not provided"})
            continue
        prefix = ([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=2", "-m"]
                  if stage == "hybrid" else [sys.executable, "-m"])
        command = prefix + ["benchmark.webshop_model_probe", "--stage", stage, "--model", str(args.model),
                            "--output", str(args.output), "--tp", str(tp), "--tokens", str(args.tokens)]
        if args.config is not None:
            command += ["--config", str(args.config)]
        print(f"[suite] starting {label}", flush=True)
        with (args.output / f"{label}.txt").open("w") as log:
            process = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        paths = ([args.output / f"hybrid_rank{rank}.json" for rank in (0, 1)] if stage == "hybrid" else [args.output / f"{label}.json"])
        quality = None
        if stage != "hf":
            try:
                quality = all(json.loads(p.read_text())["quality"]["passed"] for p in paths)
            except (OSError, KeyError, ValueError):
                quality = False
        stages.append({"stage": label, "exit_code": process.returncode, "quality_passed": quality,
                       "log": str(args.output / f"{label}.txt")})
        print(f"[suite] {label} exit={process.returncode}", flush=True)
    return {"idle_gpu_query": idle, "stages": stages, "updates": 0,
            "all_stages_succeeded": all(s.get("exit_code") == 0 and s.get("quality_passed") is not False for s in stages)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("files", "suite", "verify-fix", "hf", "vllm", "hybrid"), default="files")
    parser.add_argument("--model", type=Path, default=Path(os.getenv("MODELS_ROOT", "/gemini/space/sqs1/models")) / "Qwen3-8B")
    parser.add_argument("--output", type=Path, default=Path("analysis/webshop_model_probe_8b"))
    parser.add_argument("--config", type=Path, help="real 8B GRPO resolved.yaml, required for hybrid stage")
    parser.add_argument("--gpus", default="0,1", help="suite only: two idle GPUs in a dedicated allocation")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=2)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()
    args.model, args.output = args.model.resolve(), args.output.resolve()
    if args.config is not None:
        args.config = args.config.resolve()
    if not 1 <= args.tokens <= 256:
        parser.error("tokens must be between 1 and 256")
    if args.stage in {"hybrid", "verify-fix"} and args.config is None:
        parser.error("hybrid/verify-fix requires --config")
    label = f"vllm_tp{args.tp}" if args.stage == "vllm" else args.stage
    try:
        if args.stage == "files":
            result = audit_files(args.model, json.loads(MANIFEST.read_text()))
        else:
            result = {"hf": hf_probe, "vllm": vllm_probe, "hybrid": hybrid_probe, "suite": suite, "verify-fix": suite}[args.stage](args)
        if args.stage not in {"hybrid", "vllm"}:
            write_result(args, label, result)
        if args.stage in {"suite", "verify-fix"} and not result["all_stages_succeeded"]:
            raise RuntimeError("One or more inference stages failed execution or output-quality checks; see saved stage JSON/TXT")
        if "quality" in result and not result["quality"]["passed"]:
            raise RuntimeError("Probe outputs failed the capital/arithmetic/WebShop action checks; see saved JSON")
    except Exception as exc:
        rank = os.getenv("RANK")
        if rank is not None:
            label += f"_rank{rank}"
        write_result(args, label + "_failed", {"error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
