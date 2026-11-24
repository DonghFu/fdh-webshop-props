import ast
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from unittest.mock import patch
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

from agent_system.scienceworld_protocol import TASK_CATALOG, EVAL_COUNTS, resolve_item
from agent_system.scienceworld_simulator import canonicalize_observation, scienceworld_projection, ScienceWorldWorker
from agent_system.evaluation.scienceworld import scienceworld_episode_metrics
from benchmark.scienceworld_data import prepare, download_sources, load_source
from benchmark.scienceworld_matrix import ROOT, MODELS, METHODS, DEFAULT_METHODS, command, resolve, stream_training, pending_runs, verify_preflight


class ScienceWorldTest(unittest.TestCase):
    def test_mirror_endpoint_keeps_revision_and_checksum_and_rejects_bad_download(self):
        raw = json.dumps([{"item_id": "sciworld_0"}]).encode()
        specs = {"train": ("train/sciworld_train.json", 1, hashlib.sha256(raw).hexdigest())}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com/"}), \
                patch("benchmark.scienceworld_data.SOURCE_FILES", specs):
            with patch("benchmark.scienceworld_data.urllib.request.urlopen", return_value=io.BytesIO(raw)) as request:
                tasks = load_source(Path(tmp), "train", download=True)
                url = request.call_args.args[0]
                self.assertTrue(url.startswith("https://hf-mirror.com/datasets/AgentGym/AgentGym-RL-Data-ID/resolve/"))
                self.assertIn("99d0b7923bf126d9c6cdea5f362d2d41ccb5d493/train/sciworld_train.json", url)
                self.assertEqual(tasks[0]["item_id"], "sciworld_0")
            path = Path(tmp) / "source/sciworld_train.json"
            path.unlink()
            with patch("benchmark.scienceworld_data.urllib.request.urlopen", return_value=io.BytesIO(b"bad mirror payload")):
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    load_source(Path(tmp), "train", download=True)
            self.assertFalse(path.exists())

    def test_catalog_order_and_boundaries_are_not_alphabetically_remapped(self):
        offset = 0
        for task_type, name, count, category in TASK_CATALOG:
            first, last = resolve_item(f"sciworld_{offset}"), resolve_item(f"sciworld_{offset + count - 1}")
            self.assertEqual((first["task_name"], first["task_type"], first["variation_id"]), (name, task_type, 0))
            self.assertEqual(last["variation_id"], count - 1)
            offset += count
        for bad in ("sciworld_00", "sciworld_-1", f"sciworld_{offset}", "other_0"):
            with self.assertRaises(ValueError):
                resolve_item(bad)

    def test_disjoint_preparation_excludes_full_eval_even_for_smoke_and_refuses_corruption(self):
        # Synthetic source files retain the real 2120/200/61 count contract.
        pools, offset = {}, 0
        for _, _, count, category in TASK_CATALOG:
            pools.setdefault(category, []).extend(f"sciworld_{i}" for i in range(offset, offset + count))
            offset += count
        test = [x for category, count in EVAL_COUNTS.items() for x in pools[category][:count]]
        other = [f"sciworld_{i}" for i in range(offset) if f"sciworld_{i}" not in set(test)]
        train = test[:61] + other[:2059]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "scienceworld_agentgym/source"
            source.mkdir(parents=True)
            specs = {}
            for split, items in (("train", train), ("test", test)):
                name = f"sciworld_{split}.json"
                raw = json.dumps([{"item_id": item} for item in items]).encode()
                (source / name).write_bytes(raw)
                specs[split] = (name, len(items), hashlib.sha256(raw).hexdigest())
            with patch("benchmark.scienceworld_data.SOURCE_FILES", specs):
                download_sources(tmp)
                self.assertFalse(list(source.parent.glob("*.parquet")))
                path = prepare(tmp, eval_size="8")
                data = path.parent
                self.assertEqual(pq.read_metadata(data / "train.parquet").num_rows, 2120)
                self.assertEqual(pq.read_metadata(data / "train_disjoint.parquet").num_rows, 2059)
                self.assertEqual(pq.read_metadata(data / "test.parquet").num_rows, 200)
                actual = pq.read_table(data / "train_disjoint.parquet")["env_kwargs"].to_pylist()
                self.assertFalse(set(t["item_id"] for t in actual) & set(test))
                self.assertEqual(pq.read_metadata(path).num_rows, 8)
                prepare(tmp, eval_size="all")  # repeat is idempotent
                (source / "sciworld_test.json").write_text("[]")
                with self.assertRaises(ValueError):
                    prepare(tmp)

    def test_final_episode_scores_are_not_turn_or_batch_weighted(self):
        result = scienceworld_episode_metrics(["a", "b", "b", "c"], [100, 10, 50, 0],
            ["scienceworld/measure", "scienceworld/find", "scienceworld/find", "scienceworld/find"])
        self.assertEqual(result["val/scienceworld/overall/count"], 3)
        self.assertEqual(result["val/scienceworld/overall/score"], 50)
        self.assertAlmostEqual(result["val/success_rate"], 1/3)
        self.assertAlmostEqual(result["val/scienceworld/overall/positive_score_rate"], 2/3)
        self.assertEqual(result["val/scienceworld/find/score"], 25)

    def test_native_negative_scores_are_retained(self):
        result = scienceworld_episode_metrics(["a", "a", "b"], [0, -100, 20],
            ["scienceworld/measure", "scienceworld/measure", "scienceworld/find"])
        self.assertEqual(result["val/scienceworld/overall/score"], -40)
        self.assertEqual(result["val/success_rate"], 0)

    def test_data_download_module_imports_without_site_packages(self):
        subprocess.run([sys.executable, "-S", "-c",
            "import sys; import benchmark.scienceworld_data; "
            "assert 'pyarrow' not in sys.modules; assert 'torch' not in sys.modules"],
            cwd=ROOT, check=True, capture_output=True, text=True)

    def test_only_flat_object_lists_are_reordered_and_action_parser_is_not_code_execution(self):
        self.assertEqual(canonicalize_observation("room\n\ta zebra\n\tan apple\n"), "room\n\ta zebra\n\tan apple\n")
        text = "room\n\tan apple\n\ta zebra\n"
        self.assertEqual(canonicalize_observation(text), "room\n\ta zebra\n\tan apple\n")
        numbered = "choose\n1: apple\n2: zebra"
        self.assertEqual(canonicalize_observation(numbered), numbered)
        self.assertEqual(scienceworld_projection("<action>1</action>"), ("1", True))
        self.assertEqual(scienceworld_projection("<action>look around\nopen door</action>"), ("", False))
        self.assertEqual(scienceworld_projection("print('look around')"), ("", False))

    def test_terminal_score_is_paid_once_and_horizon_counts_agent_actions(self):
        class FakeEnv:
            def step(self, action):
                return "room", 50, False, {"score": 50}
        with patch("agent_system.scienceworld_simulator.version", return_value="1.2.3"):
            worker = ScienceWorldWorker(max_steps=2)
        worker.env = FakeEnv()
        worker.task = resolve_item("sciworld_0")
        worker.task_description = "task"
        worker.done, worker.steps, worker.score = False, 0, 0
        self.assertEqual(worker.step("<action>look around</action>")[1:3], (0, False))
        self.assertEqual(worker.step("<action>look around</action>")[1:3], (.5, True))
        self.assertEqual(worker.step("<action>look around</action>")[1:3], (0, True))

    def test_both_models_and_methods_resolve_same_task_recipe_and_smoke_is_separate(self):
        for size in MODELS:
            for method in ("grpo", "sdar"):
                cmd = command(size, method, Path("/tmp/sw") / method, "/tmp/datasets")
                cfg = resolve(cmd)
                self.assertEqual(cfg.trainer.n_gpus_per_node, 8)
                self.assertEqual(cfg.env.max_steps, 20)
                self.assertEqual(cfg.env.rollout.n, 8)
                self.assertEqual(cfg.actor_rollout_ref.rollout.n, 1)
                self.assertEqual(cfg.data.train_batch_size, 16)
                self.assertEqual(cfg.data.val_batch_size, 32)
                self.assertEqual(cfg.actor_rollout_ref.rollout.tensor_model_parallel_size, 2)
                self.assertTrue(cfg.data.train_files.endswith("train_disjoint.parquet"))
                self.assertEqual(cfg.trainer.total_training_steps, 100)
                self.assertEqual(cfg.actor_rollout_ref.actor.fsdp_config.model_dtype, "fp32")
                self.assertEqual(cfg.actor_rollout_ref.ref.fsdp_config.model_dtype, "bf16")
                self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr_warmup_steps_ratio, 0)
                self.assertEqual(cfg.actor_rollout_ref.actor.clip_ratio_low, .2)
                self.assertEqual(cfg.actor_rollout_ref.actor.clip_ratio_high, .2)
                self.assertEqual(cfg.actor_rollout_ref.rollout.temperature, 1)
                if method == "sdar":
                    self.assertEqual(cfg.algorithm.sdar.sdar_coef, .01)
                    self.assertEqual(cfg.algorithm.sdar.gate_beta, 5.)
                smoke = resolve(command(size, method, Path("/tmp/smoke"), "/tmp/data", stage="smoke"))
                self.assertEqual(smoke.trainer.total_training_steps, 1)
                self.assertTrue(smoke.data.val_files.endswith("test_first_8.parquet"))

    def test_three_grpo_scales_can_use_explicit150_without_sdar_or_smoke(self):
        for size, model in MODELS.items():
            with self.subTest(size=size):
                cmd = command(size, "grpo", Path("/tmp/sw150") / size, "/tmp/datasets", steps=150)
                cfg = resolve(cmd)
                self.assertEqual(cmd[2], "verl.trainer.main_ppo")
                self.assertEqual(Path(cfg.actor_rollout_ref.model.path).name, model)
                self.assertEqual(cfg.trainer.total_training_steps, 150)
                self.assertEqual(cfg.trainer.total_epochs, 150)
                self.assertEqual(cfg.trainer.resume_mode, "disable")
                self.assertTrue(cfg.data.train_files.endswith("/train_disjoint.parquet"))
                self.assertTrue(cfg.data.val_files.endswith("/test.parquet"))
                self.assertNotIn("sdar", cfg.algorithm)

    def test_all_seven_methods_share_scienceworld_data_reward_and_budget(self):
        self.assertEqual(DEFAULT_METHODS, ("grpo", "sdar"))
        self.assertEqual(set(METHODS), {"grpo", "gigpo", "rlsd", "sdar", "stepopsd", "agentopsd", "esopd"})
        import importlib.util
        spec = importlib.util.spec_from_file_location("scienceworld_step_spans", ROOT / "verl/trainer/ppo/step_opsd_spans.py")
        spans = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(spans)
        self.assertEqual(spans.span_mode("scienceworld"), "action_only")
        self.assertEqual(spans.peer_step_text("<action>mix beaker</action>", "scienceworld"), "mix beaker")
        for size in MODELS:
            for method in METHODS:
                with self.subTest(size=size, method=method):
                    cfg = resolve(command(size, method, Path("/tmp/sw7") / size / method, "/tmp/data", steps=150))
                    self.assertEqual(cfg.env.env_name, "scienceworld")
                    self.assertEqual(cfg.env.scienceworld.reward_mode, "score")
                    self.assertTrue(cfg.data.train_files.endswith("scienceworld_agentgym/train_disjoint.parquet"))
                    self.assertTrue(cfg.data.val_files.endswith("scienceworld_agentgym/test.parquet"))
                    self.assertEqual((cfg.env.max_steps, cfg.env.history_length, cfg.env.rollout.n), (20, 2, 8))
                    self.assertEqual((cfg.data.train_batch_size, cfg.data.val_batch_size), (16, 32))
                    self.assertEqual((cfg.actor_rollout_ref.actor.ppo_mini_batch_size,
                                      cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu), (64, 1))
                    self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                    self.assertEqual(cfg.actor_rollout_ref.actor.entropy_coeff, .001)
                    self.assertEqual(cfg.actor_rollout_ref.actor.kl_loss_coef, .01)
                    self.assertEqual(cfg.actor_rollout_ref.actor.fsdp_config.model_dtype, "fp32")
                    self.assertEqual((cfg.trainer.n_gpus_per_node, cfg.trainer.total_training_steps), (8, 150))
                    self.assertEqual((cfg.trainer.test_freq, cfg.trainer.save_freq), (5, 10))
                    self.assertEqual(cfg.trainer.resume_mode, "disable")
                    if method in ("rlsd", "sdar", "agentopsd", "esopd"):
                        key = {"agentopsd": "opsd", "esopd": "es_opd"}.get(method, method)
                        self.assertEqual(Path(cfg.algorithm[key].skills_dir), ROOT / "skills/scienceworld")
                    if method == "gigpo":
                        self.assertEqual(cfg.algorithm.adv_estimator, "gigpo")
                        self.assertEqual(cfg.algorithm.gamma, .95)
                    elif method == "agentopsd":
                        self.assertEqual(cfg.algorithm.opsd.group_prior_source, "episode_success")
                        self.assertEqual(cfg.algorithm.opsd.granularity, "turn")
                    elif method == "esopd":
                        self.assertEqual(cfg.algorithm.es_opd.divergence, "fkl")
                        self.assertEqual(cfg.algorithm.es_opd.coef, .001)
                        self.assertTrue(cfg.algorithm.es_opd.reuse_distribution_forward)
                    else:
                        self.assertEqual(cfg.algorithm.adv_estimator, "grpo")

    def test_append_skips_only_matching_completed_run_and_never_overwrites_partial(self):
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "scienceworld_preflight.json").write_text("{}")
            commands = [(m, command("4b", m, output / m, "/tmp/data", steps=150)) for m in ("grpo", "sdar")]
            configs = [resolve(cmd) for _, cmd in commands]
            run = output / "grpo"
            run.mkdir()
            OmegaConf.save(configs[0], run / "resolved.yaml", resolve=True)
            (run / "completed.json").write_text('{"method":"grpo"}')
            (run / "latest_checkpointed_iteration.txt").write_text("150")
            original = {p.name: p.read_bytes() for p in run.iterdir()}
            self.assertEqual([p[0] for p in pending_runs(output, commands, configs, append=True)], ["sdar"])
            self.assertEqual(original, {p.name: p.read_bytes() for p in run.iterdir()})
            with self.assertRaises(FileExistsError):
                pending_runs(output, commands, configs)
            for change in ("env.seed", "data.train_files", "trainer.total_training_steps", "actor_rollout_ref.model.path"):
                changed = OmegaConf.create(OmegaConf.to_container(configs[0], resolve=True))
                OmegaConf.update(changed, change, 2 if change == "env.seed" else 100 if change == "trainer.total_training_steps" else "/other")
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    pending_runs(output, commands, [changed, configs[1]], append=True)
            (run / "completed.json").unlink()
            with self.assertRaisesRegex(FileExistsError, "Unfinished"):
                pending_runs(output, commands, configs, append=True)

    def test_append_rejects_different_data_or_simulator(self):
        base = {"data": {"test": {"sha256": "same", "count": 200}},
                "packages": {"scienceworld": "1.2.3"}, "jars": {"a.jar": "abc"}, "simulator_catalog_verified": True}
        verify_preflight(base, base)
        import copy
        for field in ("data", "packages", "jars"):
            changed = copy.deepcopy(base)
            changed[field] = {}
            with self.assertRaises(ValueError):
                verify_preflight(base, changed)

    def test_sdar_teacher_uses_category_bank(self):
        source = ROOT / "verl/trainer/ppo/rlsd_utils.py"
        tree = ast.parse(source.read_text())
        definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in
                       {"SkillProvider", "load_skill_mapping", "load_skill_content"}]
        scope = {"json": json, "os": os, "Dict": Dict, "List": List, "Optional": Optional}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), scope)
        provider = scope["SkillProvider"](str(ROOT / "skills/scienceworld"))
        for category in EVAL_COUNTS:
            actual = provider.get_privileged_info_from_data_source(f"scienceworld/{category}", "unrelated prompt")
            self.assertIn(provider.skill_contents[category], actual)
            self.assertIn(provider.skill_contents["general_skills"], actual)

    def test_training_stream_exposes_all_eight_gpus(self):
        class Process:
            stdout = []
            def wait(self): return 0
        process = Process()
        class Lines(list):
            def close(self): pass
        process.stdout = Lines(["Training Progress: 1/100\n"])
        with tempfile.TemporaryDirectory() as tmp, patch("benchmark.scienceworld_matrix.subprocess.Popen", return_value=process) as launch:
            stream_training(["python", "-m", "trainer"], Path(tmp))
            self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
            self.assertIn("1/100", (Path(tmp) / "train.log").read_text())


if __name__ == "__main__":
    unittest.main()
