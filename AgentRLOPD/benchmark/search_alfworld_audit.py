"""Read-only CPU audit of released Search-QA data and ALFWorld game assets.

No Torch/Ray/FAISS/model import, service launch, dataset regeneration or network.
Search scans parquet labels; its large index is inspected by its 45-byte Flat
header only. ALFWorld executes the pinned loader's collection method via AST,
without importing TextWorld, then compares accepted task files to release hashes.
"""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shlex
import struct
from types import SimpleNamespace

from benchmark.search_corpus_probe import corpus_probe

ROOT = Path(__file__).resolve().parents[1]
ALF = Path("agent_system/environments/env_package/alfworld")
COLLECTOR = ALF / "alfworld/agents/environment/alfred_tw_env.py"
CONTRACT = ROOT / "analysis/search_alfworld_data_contract_20261015.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def semantic_search_profile(path, processed=True):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    available = set(parquet.schema_arrow.names)
    columns = (["env_kwargs", "data_source", "reward_model", "extra_info"] if processed
               else ["question", "data_source", "reward_model"])
    columns = [c for c in columns if c in available]
    ordered = hashlib.sha256()
    records, sources, questions = Counter(), Counter(), Counter()
    invalid, source_disagreements, label_disagreements, question_disagreements = [], [], [], []
    index = 0
    for batch in parquet.iter_batches(batch_size=2048, columns=columns):
        for row in batch.to_pylist():
            env = row.get("env_kwargs") if processed else row
            env = env if isinstance(env, dict) else {}
            reward = row.get("reward_model") or {}
            reward = reward if isinstance(reward, dict) else {}
            truth = env.get("ground_truth") if processed else reward.get("ground_truth")
            question = env.get("question")
            source = row.get("data_source")
            targets = truth.get("target") if isinstance(truth, dict) else None
            if isinstance(targets, str):
                targets = [targets]
            valid = (isinstance(question, str) and bool(question.strip()) and isinstance(source, str)
                     and isinstance(targets, list) and bool(targets)
                     and all(isinstance(x, str) and bool(x.strip()) for x in targets))
            if not valid:
                invalid.append(index)
            targets = sorted(targets) if valid else repr(truth)
            canonical = [question, source, targets]
            encoded = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
            ordered.update((encoded + "\n").encode())
            records[hashlib.sha256(encoded.encode()).hexdigest()] += 1
            sources[str(source)] += 1
            if isinstance(question, str):
                questions[hashlib.sha256(re.sub(r"\s+", " ", question.strip().casefold()).encode()).hexdigest()] += 1
            if processed:
                if env.get("data_source") != source:
                    source_disagreements.append(index)
                if truth != reward.get("ground_truth"):
                    label_disagreements.append(index)
                extra = row.get("extra_info") or {}
                extra = extra if isinstance(extra, dict) else {}
                if extra.get("question") != question:
                    question_disagreements.append(index)
            index += 1
    return {
        "path": str(path), "bytes": Path(path).stat().st_size, "sha256": file_hash(path),
        "rows": index, "data_sources": dict(sources), "columns": sorted(available),
        "ordered_semantic_sha256": ordered.hexdigest(),
        "unordered_semantic_sha256": digest(sorted(records.items())),
        "invalid_rows": len(invalid), "invalid_examples": invalid[:10],
        "duplicate_semantic_rows": sum(n - 1 for n in records.values()),
        "env_source_disagreements": len(source_disagreements),
        "env_reward_label_disagreements": len(label_disagreements),
        "env_extra_question_disagreements": len(question_disagreements),
    }, questions


def flat_index_header(path):
    """FAISS IndexFlat IP/L2 header, little endian Linux; never load vectors.

    Layout: fourcc, int32 d, int64 ntotal, two int64 dummy fields, bool,
    int32 metric, uint64 float count. Unknown formats stay unverified.
    """
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(45)
    result = {"path": str(path), "bytes": path.stat().st_size,
              "header_sha256": hashlib.sha256(header).hexdigest(), "full_sha256": None,
              "vectors_or_corpus_alignment_verified": False}
    if len(header) != 45 or header[:4] not in (b"IxFI", b"IxF2"):
        return {**result, "supported_flat_header": False, "magic_hex": header[:4].hex()}
    dim, total = struct.unpack_from("<iq", header, 4)
    trained = header[32]
    metric = struct.unpack_from("<i", header, 33)[0]
    floats = struct.unpack_from("<Q", header, 37)[0]
    expected = 45 + floats * 4
    return {**result, "supported_flat_header": True, "dimension": dim, "ntotal": total,
            "metric": metric, "trained": trained, "float_count": floats,
            "flat_shape_and_size_consistent": (dim > 0 and total > 0 and floats == dim * total
                                               and trained == 1 and expected == path.stat().st_size),
            "expected_flat_bytes": expected}


def audit_search(processed, assets, e5, contract):
    result, questions = {}, {}
    for split in ("train", "test"):
        profile, questions[split] = semantic_search_profile(processed / f"{split}.parquet")
        expected = contract["search"]["splits"][split]
        for key in ("rows", "data_sources", "ordered_semantic_sha256", "unordered_semantic_sha256"):
            profile["reference_" + key + "_matches"] = profile[key] == expected[key]
        result[split] = profile
    result["train_test_normalized_question_overlap"] = len(questions["train"].keys() & questions["test"].keys())
    result["overlap_note"] = "Same normalized question only; compare with the upstream reference, not automatic evidence of user-introduced leakage"
    result["asset_errors"] = {}
    try:
        result["index"] = flat_index_header(assets / "e5_Flat.index")
    except (OSError, ValueError) as e:
        result["asset_errors"]["index"] = f"{type(e).__name__}: {e}"
    try:
        result["corpus"] = corpus_probe(assets / "wiki-18.jsonl")
        if not result["corpus"]["first_record_valid_json"]:
            result["asset_errors"]["corpus"] = result["corpus"]["error"]
    except (OSError, ValueError) as e:
        result["asset_errors"]["corpus"] = f"{type(e).__name__}: {e}"
    try:
        config = json.loads((e5 / "config.json").read_text())
        result["e5"] = {"path": str(e5), "config_sha256": file_hash(e5 / "config.json"),
                        "hidden_size": config.get("hidden_size"), "model_type": config.get("model_type")}
    except (OSError, ValueError) as e:
        result["asset_errors"]["e5"] = f"{type(e).__name__}: {e}"
    dimension = result.get("index", {}).get("dimension")
    hidden = result.get("e5", {}).get("hidden_size")
    result["index_dimension_matches_encoder"] = dimension == hidden if dimension is not None and hidden is not None else None
    result["retrieval_limits"] = "No corpus scan, vector loading or model inference. Matching dimension and Flat file size alone do not prove corpus order or correct embedding weights."
    return result


def released_game_collector(source):
    tree = ast.parse(Path(source).read_text())
    task_types = next(ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TASK_TYPES" for t in n.targets))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AlfredTWEnv")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "collect_game_files")
    scope = {"os": os, "json": json, "TASK_TYPES": task_types,
             "tqdm": lambda x, **kw: x, "print": lambda *a, **kw: None}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    return scope["collect_game_files"]


def audit_alfworld(data_root, contract):
    import yaml
    from es_opd.evaluation import select_panel
    config = yaml.safe_load((ROOT / ALF / "configs/config_tw.yaml").read_text())
    config["dataset"] = {k: v.replace("$ALFWORLD_DATA", str(data_root)) if isinstance(v, str) else v
                         for k, v in config["dataset"].items()}
    collector = released_game_collector(ROOT / COLLECTOR)
    result, accepted_by_split = {}, {}
    for split, mode in (("train", "train"), ("valid_seen", "eval_in_distribution"),
                        ("valid_unseen", "eval_out_of_distribution")):
        obj = SimpleNamespace(config=config, train_eval=mode)
        collector(obj)
        games = sorted(obj.game_files)
        accepted_by_split[split] = games
        entries, mismatch = [], []
        for game in games:
            p = Path(game)
            relative = p.relative_to(data_root).as_posix()
            trajectory = p.with_name("traj_data.json")
            record = {"path": relative, "game_sha256": file_hash(p), "trajectory_sha256": file_hash(trajectory),
                      "task_type": json.loads(trajectory.read_text())["task_type"]}
            expected = contract["alfworld"]["files"].get(relative)
            record["release_042_game_match"] = bool(expected and record["game_sha256"] == expected.get("tw_042_sha256"))
            record["release_022_game_match"] = bool(expected and record["game_sha256"] == expected.get("tw_022_sha256"))
            record["release_trajectory_match"] = bool(expected and record["trajectory_sha256"] == expected.get("trajectory_sha256"))
            if not record["release_042_game_match"] or not record["release_trajectory_match"]:
                mismatch.append(relative)
            entries.append(record)
        expected_ids = contract["alfworld"]["accepted_042"][split]
        actual_ids = [row["path"] for row in entries]
        result[split] = {"accepted_games": len(games), "task_types": dict(Counter(r["task_type"] for r in entries)),
                         "accepted_path_set_matches_042": set(actual_ids) == set(expected_ids),
                         "missing_release_paths": sorted(set(expected_ids) - set(actual_ids)),
                         "extra_paths": sorted(set(actual_ids) - set(expected_ids)),
                         "release_042_game_matches": sum(r["release_042_game_match"] for r in entries),
                         "release_022_game_matches": sum(r["release_022_game_match"] for r in entries),
                         "release_trajectory_matches": sum(r["release_trajectory_match"] for r in entries),
                         "mismatch_examples": mismatch[:15], "ordered_assets_sha256": digest(entries)}
    try:
        panel = select_panel(accepted_by_split["valid_seen"], 128, 1000)
        relative_panel = [Path(p).relative_to(data_root).as_posix() for p in panel]
        result["current_fixed_seen_panel"] = {"seed": 1000, "count": 128,
            "absolute_path_sha256": hashlib.sha256("\n".join(panel).encode()).hexdigest(),
            "relative_games": relative_panel,
            "matches_release_042_panel": relative_panel == contract["alfworld"]["fixed_seen_panel_seed1000"]["relative_games"]}
    except ValueError as e:
        result["current_fixed_seen_panel"] = {"error": str(e)}
    result["logic"] = {}
    for name, path in (("domain", "logic/alfred.pddl"), ("grammar", "logic/alfred.twl2")):
        target = data_root / path
        result["logic"][name] = {"path": str(target), "exists": target.is_file(),
                                 "sha256": file_hash(target) if target.is_file() else None}
    result["note"] = "Pinned game collection, without TextWorld reset or observed worker trace. Existing runs' saved panels/configs must be checked independently."
    return result


CONFIG_KEYS = ("data.train_files", "data.val_files", "data.train_batch_size", "data.val_batch_size",
 "data.max_prompt_length", "data.max_response_length",
 "env.env_name", "env.seed", "env.max_steps", "env.rollout.n", "env.alfworld", "env.search",
 "env.alfworld.eval_dataset", "env.alfworld.fixed_eval", "env.alfworld.eval_panel_seed",
 "actor_rollout_ref.model.path", "actor_rollout_ref.actor.optim.lr", "actor_rollout_ref.actor.kl_loss_coef",
 "actor_rollout_ref.actor.ppo_mini_batch_size", "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
 "actor_rollout_ref.actor.entropy_coeff", "actor_rollout_ref.rollout.val_kwargs",
 "algorithm.adv_estimator", "algorithm.gamma", "algorithm.sdar", "algorithm.opsd", "algorithm.step_opsd",
 "trainer.total_training_steps", "trainer.test_freq", "trainer.val_before_train", "trainer.report_episode_metrics")


def read_runs():
    import yaml
    result = []
    folders = sorted({p for pattern in ("alfworld_comparison/*", "search_*/*", "esopd_alfworld*")
                      for p in (ROOT / "checkpoints").glob(pattern) if p.is_dir()
                      and any((p / name).is_file() for name in ("resolved.yaml", "es_opd_resolved.yaml", "launch.sh", "eval_panel.json"))})
    for folder in folders:
        config_file = next((folder / name for name in ("resolved.yaml", "es_opd_resolved.yaml") if (folder / name).is_file()), None)
        data, flat = {}, {}
        config_error = None
        if config_file:
            try:
                data = yaml.safe_load(config_file.read_text()) or {}
            except (OSError, yaml.YAMLError) as e:
                config_error = f"{type(e).__name__}: {e}"
        elif (folder / "launch.sh").is_file():
            # Inspect literal trainer arguments only; never execute the shell.
            try:
                words = shlex.split((folder / "launch.sh").read_text().replace("\\\n", " "), comments=True)
                for word in words:
                    key, sep, value = word.partition("=")
                    key = key.lstrip("+")
                    if sep and key in CONFIG_KEYS:
                        flat[key] = yaml.safe_load(value)
            except (ValueError, yaml.YAMLError):
                flat = {}
        fields = {}
        for key in CONFIG_KEYS:
            value = data
            for segment in key.split("."):
                value = value.get(segment) if isinstance(value, dict) else None
            fields[key] = value if config_file else flat.get(key)
        row = {"path": str(folder), "config": fields,
               "config_source": str(config_file) if config_file else "literal launch.sh arguments only, not observed process configuration",
               "config_sha256": file_hash(config_file) if config_file else None, "config_error": config_error}
        panel = folder / "eval_panel.json"
        if panel.is_file():
            try:
                value = json.loads(panel.read_text())
                row["eval_panel"] = {"count": value.get("count"), "seed": value.get("seed"),
                    "sha256": value.get("sha256"), "actual_sha256": hashlib.sha256("\n".join(value["games"]).encode()).hexdigest(),
                    "all_files_exist": all(Path(p).is_file() for p in value["games"])}
            except (OSError, ValueError, KeyError) as e:
                row["eval_panel"] = {"error": f"{type(e).__name__}: {e}"}
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", choices=("search", "alfworld", "both"), default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    contract = json.loads(CONTRACT.read_text())
    packet = {"schema": "search-alfworld-readonly-audit-v1", "label": args.label,
              "collected_at_utc": datetime.now(timezone.utc).isoformat(), "python": os.sys.executable,
              "contract_sha256": file_hash(CONTRACT), "errors": {}, "training_or_shared_assets_modified": False}
    packet["package_versions"] = {}
    for name in ("torch", "vllm", "transformers", "pyarrow", "alfworld", "textworld"):
        try:
            packet["package_versions"][name] = version(name)
        except PackageNotFoundError:
            packet["package_versions"][name] = None
    if args.task in ("both", "search"):
        try:
            packet["search"] = audit_search(Path(os.getenv("SEARCH_PROCESSED", "/gemini/space/sqs1/datasets/searchR1_processed_direct")),
                Path(os.getenv("SEARCH_DATA", "/gemini/space/sqs1/datasets/searchR1")),
                Path(os.getenv("E5_MODEL", "/gemini/space/sqs1/models/e5-base-v2")), contract)
        except Exception as e:
            packet["errors"]["search"] = f"{type(e).__name__}: {e}"
    if args.task in ("both", "alfworld"):
        try:
            packet["alfworld"] = audit_alfworld(Path(os.getenv("ALFWORLD_DATA", "/gemini/space/sqs1/datasets/alfworld")), contract)
        except Exception as e:
            packet["errors"]["alfworld"] = f"{type(e).__name__}: {e}"
    packet["runs"] = read_runs()
    upstream = json.loads((ROOT / "benchmark/upstream/SDAR_29dcb12.manifest.json").read_text())
    packet["source_files"] = {}
    for name in contract["source_paths"]:
        path = ROOT / name
        expected = upstream["files"].get(name, {}).get("sha256")
        actual = file_hash(path) if path.is_file() else None
        packet["source_files"][name] = {"sha256": actual, "upstream_sha256": expected,
                                       "matches_upstream": actual == expected if expected else None}
    output = args.output or ROOT / "analysis" / f"search_alfworld_audit_{args.label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"[audit] saved {output}; errors={packet['errors']}", flush=True)
    print("[audit] No training, Ray, GPU model, service or data/index write; only this JSON was written.")


if __name__ == "__main__":
    main()
