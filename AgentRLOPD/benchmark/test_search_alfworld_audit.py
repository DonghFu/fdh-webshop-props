import json
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from agent_system.episode_metrics import EpisodeValidationAccumulator
from benchmark.search_alfworld_audit import (ROOT, COLLECTOR, flat_index_header,
    released_game_collector, semantic_search_profile, audit_search, read_runs)
from benchmark.search_matrix import paper_training_command, resolve
from benchmark.alfworld_matrix import build_command


class EpisodeMetricsTest(unittest.TestCase):
    def test_unbiased_by_turn_count_and_unequal_validation_batches(self):
        # First batch: one immediate success, one 3-turn failure. Second: one success.
        # Legacy row mean = 2/5; unweighted batch success mean = (1/2 + 1)/2.
        acc = EpisodeValidationAccumulator()
        acc.add({"traj_uid": ["a", "b", "b", "b"], "data_source": ["nq"]*4,
                 "es_episode_success": [True, False, False, False]})
        acc.add({"traj_uid": ["c"], "data_source": ["nq"], "es_episode_success": [True]})
        result = acc.metrics()
        self.assertEqual(result["val/episode_count"], 3)
        self.assertAlmostEqual(result["val/nq/episode_success_rate"], 2/3)
        self.assertNotEqual(result["val/episode_success_rate"], 2/5)
        self.assertNotEqual(result["val/episode_success_rate"], .75)

    def test_macro_is_dataset_mean_and_conflicting_outcomes_fail(self):
        acc = EpisodeValidationAccumulator()
        acc.add({"traj_uid": ["a", "b", "c"], "data_source": ["nq", "nq", "bamboogle"],
                 "es_episode_success": [False, False, True]})
        self.assertEqual(acc.metrics()["val/episode_success_macro"], .5)
        self.assertAlmostEqual(acc.metrics()["val/episode_success_rate"], 1/3)
        with self.assertRaises(ValueError):
            acc.add({"traj_uid": ["c"], "data_source": ["bamboogle"], "es_episode_success": [False]})
        with self.assertRaises(ValueError):
            acc.add({"traj_uid": ["d"], "data_source": ["text"], "es_episode_success": [10]})

    def test_reporting_flag_is_explicit_and_does_not_change_recipe(self):
        for method in ("grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd"):
            old = paper_training_command("4b", method, Path("/tmp/check"), "http://localhost/retrieve")
            new = paper_training_command("4b", method, Path("/tmp/check"), "http://localhost/retrieve", episode_metrics=True)
            self.assertEqual(new[:-1], old)
            self.assertEqual(new[-1], "+trainer.report_episode_metrics=True")
            self.assertTrue(resolve(new).trainer.report_episode_metrics)
            _, old = build_command(method, "4b", "full", 0)
            _, new = build_command(method, "4b", "full", 0, episode_metrics=True)
            self.assertEqual(new[:-1], old)
            self.assertEqual(new[-1], "+trainer.report_episode_metrics=true")


class AssetAuditTest(unittest.TestCase):
    def test_missing_retrieval_assets_do_not_discard_dataset_evidence(self):
        truth = {"target": ["answer"]}
        row = {"data_source": "nq", "reward_model": {"ground_truth": truth},
               "extra_info": {"question": "question"},
               "env_kwargs": {"question": "question", "ground_truth": truth, "data_source": "nq"}}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference = {"search": {"splits": {}}}
            for split in ("train", "test"):
                path = directory / (split + ".parquet")
                pq.write_table(pa.Table.from_pylist([row]), path)
                reference["search"]["splits"][split] = semantic_search_profile(path)[0]
            result = audit_search(directory, directory / "missing assets", directory / "missing encoder", reference)
            self.assertTrue(result["train"]["reference_ordered_semantic_sha256_matches"])
            self.assertEqual(set(result["asset_errors"]), {"index", "corpus", "e5"})
            self.assertIsNone(result["index_dimension_matches_encoder"])

    def test_bad_saved_config_is_reported_without_losing_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "checkpoints/alfworld_comparison/grpo_4b_s0_full"
            run.mkdir(parents=True)
            (run / "resolved.yaml").write_text("broken: [")
            with patch("benchmark.search_alfworld_audit.ROOT", root):
                rows = read_runs()
            self.assertEqual(len(rows), 1)
            self.assertIsNotNone(rows[0]["config_error"])

    def test_original_preprocessor_semantics_and_broken_labels_are_detected(self):
        truth = {"target": ["Jane Austen"]}
        rows = [{"question": "Who wrote Pride and Prejudice?", "data_source": "nq",
                 "reward_model": {"ground_truth": truth}}]
        processed = [{"data_source": "nq", "reward_model": {"ground_truth": truth},
                      "extra_info": {"question": rows[0]["question"]},
                      "env_kwargs": {"question": rows[0]["question"], "data_source": "nq", "ground_truth": truth}}]
        with tempfile.TemporaryDirectory() as tmp:
            raw, cooked = Path(tmp)/"raw.parquet", Path(tmp)/"cooked.parquet"
            pq.write_table(pa.Table.from_pylist(rows), raw)
            pq.write_table(pa.Table.from_pylist(processed), cooked)
            a, _ = semantic_search_profile(raw, processed=False)
            b, _ = semantic_search_profile(cooked)
            self.assertEqual(a["ordered_semantic_sha256"], b["ordered_semantic_sha256"])
            self.assertEqual(b["invalid_rows"], 0)
            processed[0]["env_kwargs"]["ground_truth"] = {"target": []}
            pq.write_table(pa.Table.from_pylist(processed), cooked)
            bad, _ = semantic_search_profile(cooked)
            self.assertEqual(bad["invalid_rows"], 1)
            self.assertEqual(bad["env_reward_label_disagreements"], 1)

    def test_small_flat_header_detects_shape_and_truncation_without_faiss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"index"
            header = struct.pack("<4siqqq?iQ", b"IxFI", 2, 3, 0, 0, True, 0, 6)
            self.assertEqual(len(header), 45)
            path.write_bytes(header + b"\0"*24)
            good = flat_index_header(path)
            self.assertTrue(good["flat_shape_and_size_consistent"])
            self.assertEqual(good["ntotal"], 3)
            self.assertFalse(good["vectors_or_corpus_alignment_verified"])
            path.write_bytes(header + b"\0"*20)
            self.assertFalse(flat_index_header(path)["flat_shape_and_size_consistent"])
            path.write_bytes(b"unknown index")
            self.assertFalse(flat_index_header(path)["supported_flat_header"])

    def test_real_alfworld_collection_filters_unsolvable_missing_and_sliced(self):
        collect = released_game_collector(ROOT / COLLECTOR)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, game in (("valid", {"solvable": True}), ("invalid", {"solvable": False}),
                               ("Sliced", {"solvable": True}), ("missing", None)):
                directory = root/name
                directory.mkdir()
                (directory/"traj_data.json").write_text('{"task_type":"pick_and_place_simple"}')
                if game is not None:
                    (directory/"game.tw-pddl").write_text(json.dumps(game))
            obj = SimpleNamespace(train_eval="train", config={"dataset": {"data_path": str(root), "num_train_games": -1},
                                                                "env": {"task_types": [1,2,3,4,5,6]}})
            collect(obj)
            self.assertEqual(obj.game_files, [str(root/"valid/game.tw-pddl")])


if __name__ == "__main__":
    unittest.main()
