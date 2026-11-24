"""Export source-derived WebShop task identities without Torch or Ray.

Execute only the pinned upstream product/goal helper functions, preserving
their RNG and option expansion. This is a reconstruction of released code,
not the unpublished SDAR paper task manifest or an observed worker trace.
The optional index-content check uses a read-only CPU/JVM child.
"""

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import itertools
import json
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import tempfile

from benchmark.webshop_official_reference import ROOT, WEB, extract_snapshot, sha256

FILES = ("items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json")
ENGINE = WEB / "web_agent_site/engine/engine.py"
GOAL = WEB / "web_agent_site/engine/goal.py"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class UpstreamGoals:
    def __init__(self, source, data):
        self.source, self.data = Path(source), Path(data)
        self.namespace = {
            "json": json, "re": re, "Decimal": Decimal, "defaultdict": defaultdict,
            "itertools": itertools, "random": random.Random(0),
            "tqdm": lambda iterable, **kwargs: iterable, "print": lambda *args, **kwargs: None,
            "HUMAN_ATTR_PATH": str(self.data / "items_human_ins.json"),
            "PRICE_RANGE": [10.0 * i for i in range(1, 100)],
        }
        selected = {
            ENGINE: {"clean_product_keys", "generate_product_prices", "load_products"},
            GOAL: {"get_goals", "get_human_goals", "get_synthetic_goals"},
        }
        for relative, names in selected.items():
            path = self.source / relative
            nodes = [node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
            if {node.name for node in nodes} != names:
                raise ValueError(f"Missing original helper functions in {path}")
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), self.namespace)
        # Product transformations do not use randomness before price generation.
        # Cache their deterministic result; regenerate prices and goals per seed.
        self.products, *_ = self.namespace["load_products"](
            filepath=str(self.data / FILES[0]), attrpath=str(self.data / FILES[1]), human_goals=False)

    def for_seed(self, seed):
        rng = random.Random(seed)
        self.namespace["random"] = rng
        prices = self.namespace["generate_product_prices"](self.products)
        goals = self.namespace["get_goals"](self.products, prices, human_goals=False)
        # SimServer re-seeds immediately before shuffle.
        rng.seed(seed)
        rng.shuffle(goals)
        return goals


def canonical_comparison(data, canonical=None):
    result = {}
    for name in FILES:
        path = data / name
        row = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path),
               "provided_copy_byte_match": None}
        if canonical is not None:
            other = canonical / name
            if other.resolve() == path.resolve():
                raise ValueError("Comparison copy must be independent of the active data path")
            row["comparison_copy"] = str(other)
            if not other.is_file():
                raise FileNotFoundError(other)
            row["comparison_sha256"] = sha256(other)
            row["provided_copy_byte_match"] = row["sha256"] == row["comparison_sha256"]
            row["comparison_provenance"] = "Caller-supplied copy; script does not attest its download origin"
        result[name] = row
    return result


def semantic_id(goal):
    # Used only to audit candidate-pool overlap; excludes seed-dependent price.
    # Duplicate option strings may map several rows to this same semantic key.
    return digest({key: goal[key] for key in ("asin", "goal_options", "attributes")})


def expected_documents(source, products):
    """Run only the original converter's in-memory document loop, no file writes."""
    path = source / WEB / "search_engine/convert_product_file_format.py"
    loops = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.For)]
    if len(loops) != 1:
        raise ValueError("Unexpected original converter structure")
    namespace = {"all_products": products, "docs": [], "tqdm": lambda iterable, **kwargs: iterable}
    exec(compile(ast.Module(body=loops, type_ignores=[]), str(path), "exec"), namespace)
    return {doc["id"]: doc["contents"] for doc in namespace["docs"]}


def index_content_probe(index, expected):
    from benchmark.webshop_java import configure_java
    java = configure_java()
    from pyserini.pyclass import autoclass  # No dense FAISS or Torch import.
    searcher = autoclass("io.anserini.search.SimpleSearcher")(str(index))
    missing, mismatches, matched = [], [], 0
    try:
        for asin, content in expected.items():
            doc = searcher.document(asin)
            if doc is None:
                missing.append(asin)
                continue
            actual = json.loads(doc.get("raw")).get("contents")
            if actual == content:
                matched += 1
            else:
                mismatches.append({"asin": asin, "expected_contents_sha256": digest(content),
                                   "actual_contents_sha256": digest(actual)})
        return {"index": str(index), "java": java, "num_docs": int(searcher.getTotalNumDocuments()),
                "expected_documents": len(expected), "exact_contents_matches": matched,
                "missing_ids": missing, "contents_mismatch_count": len(mismatches), "mismatch_examples": mismatches[:10],
                "backend": "Anserini SimpleSearcher through pyserini.pyclass, read-only"}
    finally:
        searcher.close()


def collect(source, data, canonical=None, probe_index=None):
    import numpy as np  # CPU RNG only; exactly the upstream reset generator.
    generator = UpstreamGoals(source, data)
    print("[data] Generating released-code worker identities on CPU", flush=True)
    documents = expected_documents(source, generator.products)
    first = generator.for_seed(0)
    count = len(first)
    if count < 500:
        raise ValueError(f"Expected at least 500 goals for the released protocol; got {count}")
    rng = np.random.RandomState(1000)
    panels = [rng.choice(range(500), size=128, replace=False).tolist() for _ in range(2)]
    records = [[], []]
    train_workers = []
    train_pool = set()
    for seed in range(16):
        goals = generator.for_seed(seed)
        if len(goals) != count:
            raise ValueError("Worker seeds unexpectedly changed goal count")
        train_pool.update(semantic_id(goal) for goal in goals[500:])
        train_workers.append({"worker_seed": seed, "replicated_group_size": 8,
                              "candidate_count": count - 500, "ordered_goal_sha256": digest(goals)})
    for worker in range(128):
        seed = 1000 + worker
        goals = generator.for_seed(seed)
        for number, indices in enumerate(panels):
            idx = indices[worker]
            goal = goals[idx]
            key = semantic_id(goal)
            records[number].append({"worker_index": worker, "worker_seed": seed, "local_goal_index": idx,
                                    "goal_sha256": digest(goal), "semantic_id_excluding_price": key,
                                    "in_training_candidate_union_excluding_price": key in train_pool,
                                    "goal": goal})
    file_audit = canonical_comparison(data, canonical)
    sources = {str(relative): {"upstream_sha256": sha256(source / relative),
               "current_checkout_sha256": sha256(ROOT / relative),
               "current_matches_upstream": sha256(ROOT / relative) == sha256(source / relative)}
               for relative in (ENGINE, GOAL)}
    index_audit = {"expected_id_contents_sha256": digest(documents), "expected_document_count": len(documents),
                   "actual_index_contents_verified": False}
    if probe_index is not None:
        try:
            process = subprocess.run([sys.executable, "-m", "benchmark.webshop_data_manifest", "--child-index", str(probe_index)],
                                     input=json.dumps(documents), text=True, capture_output=True, timeout=120,
                                     cwd=ROOT)
        except subprocess.TimeoutExpired:
            process = subprocess.CompletedProcess([], 124, stdout="", stderr="Read-only index probe timed out after 120s")
        marker = "WEBSHOP_INDEX_JSON="
        line = next((line[len(marker):] for line in process.stdout.splitlines() if line.startswith(marker)), None)
        if process.returncode == 0 and line:
            index_audit["probe"] = json.loads(line)
            probe = index_audit["probe"]
            index_audit["actual_index_contents_verified"] = (probe["num_docs"] == len(documents) == probe["exact_contents_matches"])
        else:
            index_audit["probe_error"] = {"exit_code": process.returncode, "stderr": process.stderr[-4000:]}
    return {
        "schema": "webshop-source-derived-data-manifest-v1", "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation": "Source-derived released-code tasks, not an observed Ray worker trace or the paper's unpublished split",
        "python": platform.python_version(), "numpy": np.__version__, "files": file_audit,
        "function_sources": sources, "human_goals": False, "products": len(generator.products), "goals_per_worker": count,
        "index_content_audit": index_audit,
        "train": {"local_index_range": [500, count], "workers": train_workers,
                  "unique_candidate_semantic_keys_excluding_price": len(train_pool)},
        "validation": {"local_index_range": [0, 500], "sampler_seed": 1000,
                       "first_two_reset_indices": panels, "first_two_reset_records": records,
                       "note": "Each worker has its own goal order and price RNG. A numeric goal index alone is not a global task ID.",
                       "candidate_overlap_note": "Candidate-union overlap ignores price; it is not a count of tasks visited by actual training."},
        "paper_exact_split_verified": False,
        "missing_author_artifacts": ["1000 training task identities", "fixed 128 validation identities, including goal generation seeds/prices"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / WEB / "data")
    parser.add_argument("--canonical-dir", type=Path, help="Optional independent downloads from the official setup.sh URLs")
    parser.add_argument("--probe-index-content", action="store_true", help="Read 1k index document contents through CPU/JVM in a bounded child")
    parser.add_argument("--child-index", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/webshop_data_manifest.json")
    args = parser.parse_args()
    if args.child_index:
        result = index_content_probe(args.child_index, json.loads(sys.stdin.read()))
        print("WEBSHOP_INDEX_JSON=" + json.dumps(result))
        return
    with tempfile.TemporaryDirectory(prefix="webshop_goals_") as tmp:
        source = Path(tmp) / "source"
        upstream = extract_snapshot(source)
        result = collect(source, args.data_dir.resolve(), args.canonical_dir.resolve() if args.canonical_dir else None,
                         ROOT / WEB / "search_engine/indexes_1k" if args.probe_index_content else None)
        result["upstream_commit"] = upstream["commit"]
        result["upstream_archive_sha256"] = upstream["archive_sha256"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"[data] products={result['products']}; goals/worker={result['goals_per_worker']}; saved {args.output}")
    print("[data] No GPU, Ray, training, source/data/index writes or dependency installation. Optional index probe uses read-only CPU/JVM.")
    print("[data] Paper's exact 1000/128 split is not supplied by this reconstruction.")


if __name__ == "__main__":
    main()
