"""CPU checks of held-out IDs, recipe identity and endpoint-only selection."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

from agent_system.scienceworld_protocol import EVAL_COUNTS, TASK_CATALOG, resolve_item
from benchmark.scienceworld_esopd_recipe import PROFILES, SPLIT_VERSION, partition, prepare_pilot
from benchmark.scienceworld_esopd_retrain import ARMS, select_profile, matrix_command, main
from benchmark.scienceworld_matrix import command, resolve


def source_tasks():
    pools, offset = defaultdict(list), 0
    for _, _, count, category in TASK_CATALOG:
        pools[category].extend(f"sciworld_{i}" for i in range(offset, offset + count))
        offset += count
    test = [item for category, count in EVAL_COUNTS.items() for item in pools[category][:count]]
    others = [f"sciworld_{i}" for i in range(offset) if f"sciworld_{i}" not in set(test)]
    others.sort(key=lambda item: hashlib.sha256(item.encode()).hexdigest())
    return [resolve_item(item) for item in test[:61] + others[:2059]], [resolve_item(item) for item in test]


class ScienceWorldESOPDRetrainTest(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_contains_no_official_test_ids(self):
        train, test = source_tasks()
        fit, dev = partition(train, test)
        self.assertEqual((len(fit), len(dev)), (1931, 128))
        self.assertEqual(dev, partition(train[::-1], test[::-1])[1])
        pools = [set(t["item_id"] for t in pool) for pool in (fit, dev, test)]
        self.assertFalse(pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2])
        self.assertEqual(len(pools[0] | pools[1]), 2059)

    def test_preparation_preserves_existing_files_and_rejects_corruption(self):
        train, test = source_tasks()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scienceworld_agentgym"
            (root / "source").mkdir(parents=True)
            specs = {}
            for name, tasks in (("train", train), ("test", test)):
                raw = json.dumps([{"item_id": t["item_id"]} for t in tasks]).encode()
                (root / "source" / f"{name}.json").write_bytes(raw)
                specs[name] = (f"{name}.json", len(tasks), hashlib.sha256(raw).hexdigest())
            sentinel = root / "test.parquet"
            sentinel.write_bytes(b"original-test-untouched")
            with patch("benchmark.scienceworld_data.SOURCE_FILES", specs), patch("benchmark.scienceworld_esopd_recipe.SOURCE_FILES", specs):
                first = prepare_pilot(tmp)
                before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
                self.assertEqual(prepare_pilot(tmp), first)
                self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()})
                self.assertEqual(sentinel.read_bytes(), b"original-test-untouched")
                (root / "esopd_pilot_dev.parquet").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Corrupted"):
                    prepare_pilot(tmp)

    def test_resolved_profiles_preserve_every_other_protocol_field(self):
        for size in ("1p7b", "4b", "8b"):
            configs = {arm: resolve(command(size, "esopd", Path("/tmp/out") / arm, "/tmp/data", 40,
                                  esopd_profile=arm, data_split="pilot128", scienceworld_audit=True)) for arm in ARMS}
            for arm, cfg in configs.items():
                self.assertEqual(cfg.env.max_steps, 20)
                self.assertEqual(cfg.env.history_length, 2)
                self.assertEqual(cfg.env.rollout.n, 8)
                self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                self.assertEqual(cfg.trainer.total_training_steps, 40)
                self.assertEqual(cfg.trainer.resume_mode, "disable")
                self.assertTrue(cfg.data.val_files.endswith("esopd_pilot_dev.parquet"))
                self.assertTrue(cfg.algorithm.es_opd.scienceworld_audit)
                self.assertFalse(cfg.algorithm.es_opd.successful_episodes_only)
                for key, value in PROFILES[arm].items():
                    self.assertEqual(cfg.algorithm.es_opd[key], value)
            full = resolve(command(size, "esopd", Path("/tmp/full"), "/tmp/data", 150,
                           esopd_profile="delayed_weak"))
            self.assertTrue(full.data.train_files.endswith("train_disjoint.parquet"))
            self.assertTrue(full.data.val_files.endswith("/test.parquet"))
            self.assertEqual(full.trainer.total_training_steps, 150)
        with self.assertRaisesRegex(ValueError, "only to method=esopd"):
            command("4b", "grpo", Path("/tmp/out"), "/tmp/data", esopd_profile="matched_zero")

    def fixture(self, root, scores=(30, .83, 35)):
        fit, dev = partition(*source_tasks())
        split = dict(version=SPLIT_VERSION, train_count=1931, dev_count=128, test_overlap=0,
                     train_item_ids=[t["item_id"] for t in fit], dev_item_ids=[t["item_id"] for t in dev])
        for arm, score in zip(ARMS, scores):
            cohort = root / arm
            run = cohort / "esopd"
            run.mkdir(parents=True)
            cmd = command("4b", "esopd", run, "/tmp/data", 40, seed=0,
                          esopd_profile=arm, data_split="pilot128", scienceworld_audit=True)
            launch = dict(esopd_profile=arm, data_split="pilot128", model="/models/Qwen3-4B", seed=0,
                          steps=40, protocol="scienceworld_holdout128_v1", command=cmd)
            (run / "launch.json").write_text(json.dumps(launch))
            (run / "completed.json").write_text('{"method":"esopd"}')
            (run / "latest_checkpointed_iteration.txt").write_text("40")
            # A huge intermediate dev score must NOT win model selection.
            rows = [dict(step=s, **{"val/scienceworld/overall/score": score if s == 40 else 99.,
                                    "val/scienceworld/overall/success_rate": 0.}) for s in range(1, 41)]
            (run / "iteration_metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            (cohort / "esopd_pilot.manifest.json").write_text(json.dumps(split))

    def test_selection_uses_only_completed_final_dev_and_stops_if_zero_control_wins(self):
        for scores, expected in (((30, .83, 35), "delayed_weak"), ((30, 31, 31), "reference"),
                                 ((30, 30, 30), None), ((35, 34, 33), None)):
            with self.subTest(scores=scores), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root, scores)
                selected = select_profile(root, "4b", 0, 40)
                self.assertEqual(selected["selected_profile"], expected)

    def test_selection_rejects_mismatched_seed_or_recipe_and_failed_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                select_profile(root, "4b", 1, 40)
            path = root / "delayed_weak/esopd/launch.json"
            launch = json.loads(path.read_text())
            launch["command"].append("env.max_steps=40")
            path.write_text(json.dumps(launch))
            with self.assertRaisesRegex(ValueError, "differ beyond"):
                select_profile(root, "4b", 0, 40)
            (root / "reference/esopd/failed.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "failed pilot"):
                select_profile(root, "4b", 0, 40)

    def test_workflow_serializes_pilots_then_fresh_full_and_stops_on_control_win(self):
        for scores, full_expected in (((30, .83, 35), True), ((35, .83, 34), False)):
            with self.subTest(scores=scores), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "scienceworld_esopd_retrain_4b_test"
                calls = []
                def launch(cmd, **kwargs):
                    self.assertTrue(kwargs["check"])
                    calls.append(cmd)
                    if len(calls) == 1:
                        self.fixture(output / "pilots", scores)
                    self.assertNotIn("--append", cmd)
                    self.assertNotIn("--resume", cmd)
                argv = ["retrain", "--model", "4b", "--output-root", str(output)]
                with patch.object(sys, "argv", argv), \
                        patch("benchmark.scienceworld_esopd_retrain.prepare_pilot", return_value={}), \
                        patch("benchmark.scienceworld_esopd_retrain.subprocess.run", side_effect=launch), \
                        patch("builtins.print"):
                    main()
                self.assertEqual(len(calls), 4 if full_expected else 3)
                self.assertEqual([cmd[cmd.index("--esopd-profile") + 1] for cmd in calls[:3]], list(ARMS))
                self.assertTrue((output / "selection.json").is_file())
                self.assertEqual((output / "workflow_completed.json").exists(), full_expected)
                if full_expected:
                    cmd = calls[-1]
                    self.assertEqual(cmd[cmd.index("--data-split") + 1], "official")
                    self.assertEqual(cmd[cmd.index("--steps") + 1], "150")
                    self.assertEqual(cmd[cmd.index("--esopd-profile") + 1], "delayed_weak")

    def test_dry_run_is_config_only_and_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "scienceworld_esopd_retrain_4b_test"
            argv = ["retrain", "--model", "4b", "--output-root", str(output), "--dry-run"]
            with patch.object(sys, "argv", argv), \
                    patch("benchmark.scienceworld_esopd_retrain.subprocess.run") as launch, \
                    patch("benchmark.scienceworld_esopd_retrain.prepare_pilot") as prepare, \
                    patch("builtins.print"):
                main()
            self.assertEqual(launch.call_count, 5)
            self.assertTrue(all(c.args[0][-1] == "--dry-run" for c in launch.call_args_list))
            self.assertFalse(output.exists())
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
