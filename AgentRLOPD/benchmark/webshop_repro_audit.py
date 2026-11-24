"""Read-only CPU audit of a WebShop training container and its retrieval inputs.

No Git, Ray service, training, checkpoint load, dependency installation or GPU
allocation. Optional Lucene probes run in a bounded child process. Reports
describe the container at inspection time, not a historical worker snapshot.
"""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
from importlib.metadata import PackageNotFoundError, distribution, version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WEB = Path("agent_system/environments/env_package/webshop/webshop")
SOURCE_FILES = (
    "benchmark/webshop_matrix.py", "benchmark/search_webshop_example_recipe.py",
    "agent_system/environments/env_manager.py", "agent_system/multi_turn_rollout/rollout_loop.py",
    "agent_system/multi_turn_rollout/utils.py", "agent_system/reward_manager/episode.py",
    "agent_system/environments/env_package/webshop/envs.py",
    "agent_system/environments/env_package/webshop/projection.py",
    str(WEB/"web_agent_site/engine/engine.py"), str(WEB/"web_agent_site/engine/goal.py"),
    str(WEB/"web_agent_site/envs/web_agent_text_env.py"),
    "verl/workers/actor/dp_actor.py", "verl/utils/vllm_compat.py",
    "verl/workers/sharding_manager/fsdp_vllm.py",
    "verl/trainer/ppo/opsd_utils.py", "verl/trainer/ppo/opsd_ray_trainer.py",
    "verl/trainer/ppo/step_opsd_utils.py", "verl/trainer/ppo/step_opsd_ray_trainer.py",
    "verl/trainer/ppo/rlsd_utils.py", "verl/trainer/ppo/sdar_utils.py", "gigpo/core_gigpo.py",
)


def file_info(path, hash_contents=True):
    path = Path(path)
    info = {"path": str(path), "resolved": str(path.resolve()), "exists": path.is_file()}
    if path.is_file():
        stat = path.stat()
        info.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if hash_contents:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024*1024), b""):
                    digest.update(block)
            info["sha256"] = digest.hexdigest()
    return info


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return {"audit_error": str(exc)}


def module_info(name):
    try:
        spec = importlib.util.find_spec(name)
        return {"origin": spec.origin, "search_locations": list(spec.submodule_search_locations or [])} if spec else None
    except (ImportError, ValueError) as exc:
        return {"audit_error": str(exc)}


def live_workers():
    result = []
    if not Path("/proc").is_dir():
        return {"available": False}
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            args = (process/"cmdline").read_bytes().decode(errors="replace").split("\0")
            modules = [a for a in args if a.startswith(("verl.trainer.main_", "benchmark.webshop_matrix"))]
            if not modules:
                continue
            # Do not export arbitrary process arguments or environment secrets.
            settings = [a for a in args if a.startswith(("actor_rollout_ref.model.path=", "trainer.default_local_dir="))]
            result.append({"pid": int(process.name), "executable": str((process/"exe").resolve()),
                "cwd": str((process/"cwd").resolve()), "module": modules, "settings": settings})
        except OSError:
            continue
    return {"available": True, "processes": result}


def catalog_ids(products):
    return {str(p["asin"]) for p in products if isinstance(p, dict) and "asin" in p
            and str(p["asin"]) != "nan" and len(str(p["asin"])) <= 10}


def filter_hits(document_ids, valid_ids):
    return [asin for asin in document_ids if asin in valid_ids]


def query_samples(products):
    queries = []
    for product in products:
        if not isinstance(product, dict):
            continue
        value = product.get("query") or product.get("name")
        if isinstance(value, str) and value.strip() and value.strip() not in queries:
            queries.append(value.strip()[:200])
        if len(queries) >= 12:
            break
    return queries


def search_probe(index, catalog, queries):
    # pyserini.search eagerly imports dense FAISS encoders in 0.17, although
    # BM25 does not use them. Use the exact Java object wrapped by its public
    # LuceneSearcher instead; this does not patch the training environment.
    sys.path.insert(0, str(ROOT))
    from benchmark.webshop_java import configure_java
    java = configure_java()
    from pyserini.pyclass import autoclass

    products = read_json(catalog)
    if not isinstance(products, list):
        raise ValueError("Catalog must be a product list")
    valid_ids = catalog_ids(products)
    searcher = autoclass("io.anserini.search.SimpleSearcher")(str(index))
    result = {"index": str(index), "num_docs": int(searcher.getTotalNumDocuments()), "catalog_unique_products": len(valid_ids),
              "backend": "Anserini SimpleSearcher through pyserini.pyclass; no dense-FAISS import",
              "java": java, "note": "Diagnostic query subset, not task success or full-goal retrieval recall", "conditions": []}
    # Fresh searcher starts with the installed Pyserini default, matching the
    # current environment. The second condition explicitly matches PivotOPD D.2.
    for condition in ("installed_default", "bm25_k1_1.5_b_0.75"):
        if condition != "installed_default":
            searcher.setBM25(1.5, .75)
        rows = []
        for query in queries:
            hits = searcher.search(query, 50)
            ids = [str(json.loads(searcher.document(hit.docid).get("raw"))["id"]) for hit in hits]
            kept = filter_hits(ids, valid_ids)
            rows.append({"query": query, "raw_hits": len(ids), "retained_hits": len(kept),
                         "raw_ids": ids, "retained_ids": kept})
        result["conditions"].append({"condition": condition, "similarity": str(searcher.getSimilarity()), "rows": rows,
            "zero_retained_queries": sum(not r["retained_hits"] for r in rows),
            "total_raw_hits": sum(r["raw_hits"] for r in rows),
            "total_retained_hits": sum(r["retained_hits"] for r in rows)})
    result["catalog_ids_present"] = sum(searcher.document(asin) is not None for asin in valid_ids)
    searcher.close()
    return result


def prior_probe():
    """Execute only the actual prior helper on explicitly CPU-only tensors."""
    import torch

    path = ROOT/"verl/trainer/ppo/opsd_utils.py"
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_group_mean_v0")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    compute = namespace["compute_group_mean_v0"]
    rows = []
    for successes in (0, 1, 2, 4, 8):
        rewards = torch.tensor([[10. if i < successes else 0.] for i in range(8)], device="cpu")
        mask = torch.ones_like(rewards)
        groups = ["task"]*8
        trajectories = [f"trajectory_{i}" for i in range(8)]
        actual = compute(rewards, mask, groups, trajectories)
        # Replay exactly the same episodes with binary rewards as required by
        # AgentOPSD Algorithm 1 / Proposition 7, without changing the helper.
        binary = compute((rewards > 0).float(), mask, groups, trajectories)
        expected = min(1-1e-4, max(1e-4, successes/8))
        rows.append({"successes": successes, "group_size": 8, "reward_scale_10_actual_prior": actual.tolist(),
                     "binary_reward_actual_prior": binary.tolist(), "paper_success_fraction_prior": expected,
                     "scale_10_matches_paper": bool(torch.allclose(actual, torch.full_like(actual, expected), atol=1e-6))})
    return {"source": file_info(path), "torch": torch.__version__, "tensor_device": "cpu", "cases": rows}


def collect(label, probe_search=False):
    print(f"[audit] {label}: source, packages and model metadata (no weights)", flush=True)
    result = {"schema": "webshop-repro-audit-v1", "label": label,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(), "root": str(ROOT),
        "python": {"executable": sys.executable, "prefix": sys.prefix, "version": sys.version,
                   "sys_path": sys.path}, "host": platform.node(), "platform": platform.platform(),
        "environment": {k: os.environ.get(k) for k in ("CONDA_DEFAULT_ENV", "CONDA_PREFIX", "JAVA_HOME", "JVM_PATH",
            "MODELS_ROOT", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "VLLM_ATTENTION_BACKEND", "VLLM_USE_V1")},
        "packages": {}, "modules": {}, "source_files": {}, "live_training": live_workers()}
    for package in ("torch", "vllm", "transformers", "ray", "flash-attn", "pyserini", "pyjnius", "spacy", "gym", "numpy", "omegaconf", "verl"):
        try:
            dist = distribution(package)
            result["packages"][package] = {"version": version(package),
                "direct_url": json.loads(dist.read_text("direct_url.json") or "null")}
        except PackageNotFoundError:
            result["packages"][package] = None
    for module in ("verl", "agent_system", "es_opd", "vllm", "transformers", "pyserini"):
        result["modules"][module] = module_info(module)
    for relative in SOURCE_FILES:
        result["source_files"][relative] = file_info(ROOT/relative)
    for module in ("verl", "agent_system"):
        locations = (result["modules"].get(module) or {}).get("search_locations", [])
        if result["modules"].get(module) is None:
            result["modules"][module] = {"found": False}
        result["modules"][module]["matches_requested_checkout"] = any(Path(p).resolve() == (ROOT/module).resolve() for p in locations)
    result["hardware"] = {"cpu_count": os.cpu_count()}
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
            text=True, capture_output=True, timeout=5)
        result["hardware"]["gpu_query"] = {"exit_code": query.returncode, "output": query.stdout[:5000], "error": query.stderr[:1000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["hardware"]["gpu_query"] = {"error": str(exc)}
    result["revision_stamp"] = file_info(ROOT/".webshop_code_revision")
    if result["revision_stamp"]["exists"]:
        result["revision_stamp"]["value"] = (ROOT/".webshop_code_revision").read_text().strip()
    data_root = ROOT/WEB/"data"
    result["data_files"] = {name: file_info(data_root/name) for name in (
        "items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json")}
    products = read_json(data_root/"items_shuffle_1000.json")
    result["catalog"] = {"is_product_list": isinstance(products, list)}
    if isinstance(products, list):
        result["catalog"].update(rows=len(products), unique_valid_asins=len(catalog_ids(products)),
            first_five_asins=[p.get("asin") for p in products[:5]], probe_queries=query_samples(products))
    index_root = ROOT/WEB/"search_engine"
    result["indexes"] = {}
    for name in ("indexes", "indexes_1k"):
        path = index_root/name
        result["indexes"][name] = {"path": str(path), "exists": path.is_dir(),
            "files": [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(path.iterdir()) if p.is_file()] if path.is_dir() else []}
    skills = ROOT/"skills/webshop"
    mapping = read_json(skills/"skill_mapping.json")
    result["skills"] = {"mapping": mapping, "files": [file_info(p) for p in sorted(skills.glob("*.md"))]}
    result["models"] = {}
    for name in ("Qwen3-4B", "Qwen3-8B"):
        path = Path(os.environ.get("MODELS_ROOT", "/gemini/space/sqs1/models"))/name
        info = {"path": str(path), "metadata": {}, "weights": [file_info(p, False) for p in sorted(path.glob("*.safetensors"))]}
        for filename in ("config.json", "tokenizer_config.json", "generation_config.json", "model.safetensors.index.json"):
            info["metadata"][filename] = {**file_info(path/filename), "content": read_json(path/filename)}
        result["models"][name] = info
    result["search_probes"] = []
    from analysis.webshop_report import NAME, selected_config
    result["run_configs"] = []
    for cohort in ("webshop_1k_4b_20261011_093735", "webshop_1k_8b_20261012_200436"):
        directory = ROOT/"checkpoints"/cohort
        if not directory.is_dir():
            result["run_configs"].append({"cohort": cohort, "missing": True}); continue
        for folder in sorted(directory.iterdir()):
            if not folder.is_dir() or not NAME.fullmatch(folder.name):
                continue
            metadata = read_json(folder/"launch.json")
            result["run_configs"].append({"cohort": cohort, "run": folder.name,
                "git_commit_recorded": metadata.get("git_commit"), "config": selected_config(folder, metadata),
                "resolved_file": file_info(folder/"resolved.yaml")})
    print("[audit] AgentOPSD reward-scale prior check on CPU", flush=True)
    try:
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child-prior"],
            text=True, capture_output=True, timeout=45,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        marker = "WEBSHOP_AUDIT_JSON="
        record = next((line[len(marker):] for line in reversed(process.stdout.splitlines()) if line.startswith(marker)), None)
        result["agentopsd_prior_probe"] = json.loads(record) if record and process.returncode == 0 else {
            "exit_code": process.returncode, "error": process.stderr[-3000:]}
    except subprocess.TimeoutExpired:
        result["agentopsd_prior_probe"] = {"error": "CPU prior probe timed out"}
    if probe_search and isinstance(products, list):
        for name in ("indexes", "indexes_1k"):
            index = index_root/name
            if not index.is_dir():
                result["search_probes"].append({"index": name, "skipped": "directory missing"}); continue
            print(f"[audit] Lucene {name}: 12 queries, default and explicit BM25; CPU only", flush=True)
            command = [sys.executable, str(Path(__file__).resolve()), "--child-index", str(index),
                       "--child-catalog", str(data_root/"items_shuffle_1000.json")]
            try:
                process = subprocess.run(command, input=json.dumps(query_samples(products)), text=True,
                    capture_output=True, timeout=120)
                marker = "WEBSHOP_AUDIT_JSON="
                record = next((line[len(marker):] for line in reversed(process.stdout.splitlines()) if line.startswith(marker)), None)
                result["search_probes"].append(json.loads(record) if record and process.returncode == 0 else {
                    "index": name, "exit_code": process.returncode, "error": process.stderr[-5000:], "stdout_tail": process.stdout[-1500:]})
            except subprocess.TimeoutExpired:
                result["search_probes"].append({"index": name, "error": "CPU child timed out after 120 seconds"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="container")
    parser.add_argument("--probe-search", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child-index", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--child-catalog", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--child-prior", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child_prior:
        print("WEBSHOP_AUDIT_JSON="+json.dumps(prior_probe())); return
    if args.child_index:
        record = search_probe(args.child_index, args.child_catalog, json.loads(sys.stdin.read()))
        print("WEBSHOP_AUDIT_JSON="+json.dumps(record, ensure_ascii=False)); return
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("label must contain letters, digits, underscore or hyphen")
    result = collect(args.label, args.probe_search)
    output = args.output or Path(f"analysis/webshop_repro_audit_{args.label}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n"); temporary.replace(output)
    print(f"Read-only CPU audit saved: {output}")
    print("This is the current container state; it does not prove historical worker source or weight integrity.")


if __name__ == "__main__":
    main()
