"""Small CPU-only follow-up: corpus magic bytes, ALF game fields and saved panels.

No full corpus/index scan, GPU imports, service requests or asset modifications.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from benchmark.search_alfworld_audit import ROOT, CONTRACT, digest, file_hash
from benchmark.search_corpus_probe import corpus_probe

REFERENCE = ROOT / "analysis/alfworld_unseen_field_reference_20261015.json"
RECORD_LIMIT = 1024 * 1024


def relative_game(path):
    parts = Path(path).parts
    if "json_2.1.1" not in parts:
        raise ValueError(f"Cannot normalize ALFWorld game path: {path}")
    return Path(*parts[parts.index("json_2.1.1"):]).as_posix()


def panel_probe(folder, expected):
    path = Path(folder) / "eval_panel.json"
    result = {"path": str(path)}
    try:
        data = json.loads(path.read_text())
        games = data["games"]
        relative = [relative_game(p) for p in games]
        result.update(count=len(games), seed=data.get("seed"),
                      absolute_sha256=hashlib.sha256("\n".join(games).encode()).hexdigest(),
                      stored_sha256_matches=data.get("sha256") == hashlib.sha256("\n".join(games).encode()).hexdigest(),
                      relative_sha256=digest(relative),
                      ordered_tasks_match_reference=relative == expected,
                      task_set_matches_reference=set(relative) == set(expected),
                      all_files_exist=all(Path(p).is_file() for p in games))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def game_profile(raw):
    game = json.loads(raw)
    if not isinstance(game, dict):
        raise ValueError("Game JSON is not an object")
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(), "json_sha256": digest(game),
            "field_sha256": {k: digest(v) for k, v in game.items()}}


def alfworld_probe(data_root, reference):
    root = Path(data_root)
    result = {"data_root": str(root), "resolved_data_root": str(root.resolve()),
              "games": [], "changed_game_examples": [], "errors": {}}
    for relative, expected in reference["files"].items():
        try:
            path = root / relative
            if path.stat().st_size > 4 * RECORD_LIMIT:
                raise ValueError("Game exceeds the 4 MiB inspection limit")
            raw = path.read_bytes()
            actual = game_profile(raw)
            differing = sorted(k for k in expected["field_sha256"].keys() | actual["field_sha256"].keys()
                               if expected["field_sha256"].get(k) != actual["field_sha256"].get(k))
            row = {"path": relative, "raw_matches_042": actual["raw_sha256"] == expected["raw_sha256"],
                   "parsed_json_matches_042": actual["json_sha256"] == expected["json_sha256"],
                   "different_fields": differing, **actual}
            result["games"].append(row)
            # Public game fields for diagnosing actual differences after Git return.
            # Only two samples; exclude big games rather than truncating valid JSON.
            if differing and len(result["changed_game_examples"]) < 2 and len(raw) <= 256 * 1024:
                game = json.loads(raw)
                result["changed_game_examples"].append({"path": relative,
                    "different_field_values": {k: game.get(k) for k in differing}})
        except (OSError, ValueError) as exc:
            result["errors"][relative] = f"{type(exc).__name__}: {exc}"
    result["checked_games"] = len(result["games"])
    result["raw_matches_042"] = sum(r["raw_matches_042"] for r in result["games"])
    result["parsed_json_matches_042"] = sum(r["parsed_json_matches_042"] for r in result["games"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text())
    contract = json.loads(CONTRACT.read_text())
    packet = {"schema": "search-alfworld-followup-v1", "label": args.label,
              "collected_at_utc": datetime.now(timezone.utc).isoformat(),
              "reference_sha256": file_hash(REFERENCE), "training_or_assets_modified": False,
              "corpus": corpus_probe(Path(os.getenv("SEARCH_DATA", "/gemini/space/sqs1/datasets/searchR1")) / "wiki-18.jsonl"),
              "alfworld": alfworld_probe(os.getenv("ALFWORLD_DATA", "/gemini/space/sqs1/datasets/alfworld"), reference)}
    expected = contract["alfworld"]["fixed_seen_panel_seed1000"]["relative_games"]
    folders = sorted({p.parent for pattern in ("alfworld_comparison/*/eval_panel.json",
        "search_*/*/eval_panel.json", "esopd_alfworld*/eval_panel.json")
        for p in (ROOT / "checkpoints").glob(pattern)})
    packet["saved_panels"] = [panel_probe(p, expected) for p in folders]
    output = args.output or ROOT / "analysis" / f"search_alfworld_followup_{args.label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
    print(f"[followup] saved {output}", flush=True)
    print(f"[corpus] container={packet['corpus'].get('detected_container')}; "
          f"valid_first_json={packet['corpus']['first_record_valid_json']}; error={packet['corpus'].get('error')}")
    print(f"[alfworld] checked={packet['alfworld']['checked_games']}; "
          f"parsed_matches={packet['alfworld']['parsed_json_matches_042']}; "
          f"errors={len(packet['alfworld']['errors'])}; saved_panels={len(folders)}")


if __name__ == "__main__":
    main()
