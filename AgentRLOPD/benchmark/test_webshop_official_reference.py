"""Check source isolation and the actual shell-expanded official arguments on CPU."""

import json
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from benchmark.webshop_official_reference import (
    EXAMPLES, WEB, check_free_gpus, check_model, example_body, export_evidence, extract_snapshot,
    inspect_module_sources, overrides, prepare, render_script,
    validate_matched_data_manifest,
)


class OfficialReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)
        cls.source = cls.directory / "source"
        cls.manifest = extract_snapshot(cls.source)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_verbatim_archive_and_never_reuse_modified_source(self):
        self.assertEqual(self.manifest["commit"], "29dcb12a55d8fc17ba6ae03fd0a69048f43051f3")
        self.assertEqual(len(self.manifest["files"]), 1358)
        with self.assertRaises(FileExistsError):
            extract_snapshot(self.source)

    def test_real_upstream_namespace_package_and_regular_package(self):
        self.assertFalse((self.source / "agent_system/__init__.py").exists())
        specs = inspect_module_sources(self.source, {**os.environ, "PYTHONPATH": str(self.source)})
        self.assertIsNone(specs["agent_system"]["origin"])
        self.assertTrue(specs["agent_system"]["search_locations"])
        self.assertEqual(Path(specs["verl"]["origin"]).resolve(), (self.source / "verl/__init__.py").resolve())

    def test_namespace_with_external_contribution_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            external = Path(tmp)
            (external / "agent_system").mkdir()
            environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(self.source), str(external)))}
            with self.assertRaisesRegex(RuntimeError, "Wrong source imported for agent_system"):
                inspect_module_sources(self.source, environment)

    def test_missing_source_package_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "missing|Wrong source"):
                inspect_module_sources(source, {**os.environ, "PYTHONPATH": str(source)})

    def test_real_bash_expansion_and_hydra_resolution(self):
        binary_dir = self.directory / "bin"
        binary_dir.mkdir(exist_ok=True)
        recorder = binary_dir / "python3"
        recorder.write_text(f"#!{sys.executable}\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n")
        recorder.chmod(0o755)
        for method in EXAMPLES:
            with self.subTest(method=method):
                body = example_body(self.source, method)
                self.assertNotIn("pkill", body)
                self.assertNotIn("ray stop", body)
                self.assertNotIn("http_proxy", body)
                original = (self.source / EXAMPLES[method]).read_text()
                self.assertIn(body[body.index("python3 -m"):].strip(), original)
                for mode in ("eval", "train"):
                    changes = overrides(self.directory / "run with space", Path("/models/Qwen3-1.7B"), mode)
                    args = [f"{key}={json.dumps(value)}" for key, value in changes.items()]
                    shell = render_script(self.source, method)
                    process = subprocess.run(["bash", "-c", shell, "official", *args], text=True,
                        env={**os.environ, "PATH": str(binary_dir) + os.pathsep + os.environ["PATH"]},
                        capture_output=True, check=True)
                    expanded = json.loads(process.stdout)
                    with initialize_config_dir(config_dir=str(self.source / "verl/trainer/config"), version_base=None):
                        cfg = compose(config_name="ppo_trainer", overrides=expanded[2:])
                    self.assertEqual(cfg.trainer.n_gpus_per_node, 2)
                    self.assertEqual(cfg.trainer.total_epochs, 150)
                    self.assertEqual(cfg.trainer.val_only, mode == "eval")
                    self.assertEqual(cfg.data.train_batch_size, 16)
                    self.assertEqual(cfg.data.val_batch_size, 128)
                    self.assertEqual(cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu, 8)
                    self.assertEqual(cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu, 16)
                    self.assertFalse(cfg.actor_rollout_ref.rollout.enforce_eager)
                    self.assertFalse(cfg.actor_rollout_ref.rollout.free_cache_engine)
                    self.assertEqual(cfg.actor_rollout_ref.rollout.gpu_memory_utilization, .6)
                    self.assertTrue(cfg.env.webshop.use_small)
                    self.assertFalse(cfg.env.webshop.human_goals)
                    self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                    self.assertEqual(cfg.data.train_files, str(self.directory / "run with space/data/train.parquet"))
                    if method == "sdar":
                        self.assertEqual(cfg.algorithm.sdar.sdar_coef, .01)
                        self.assertEqual(cfg.algorithm.sdar.gate_beta, 5.)

    def test_paper_resource_variant_changes_only_gpu_count(self):
        base = overrides(self.directory, Path("/models/Qwen3-1.7B"), "train")
        paper = overrides(self.directory, Path("/models/Qwen3-1.7B"), "train", "paper8")
        self.assertEqual(paper.pop("trainer.n_gpus_per_node"), 8)
        self.assertEqual(base, paper)

    def test_8b_profile_requires_original_untied_head_and_records_minimal_runtime_patch(self):
        import ast
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            cfg = {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "tie_word_embeddings": False}
            (model / "config.json").write_text(json.dumps(cfg))
            (model / "model.safetensors").write_bytes(b"test header only")
            check_model(model, "8b")
            cfg["tie_word_embeddings"] = True
            (model / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                check_model(model, "8b")
            for asset in (WEB / "data", WEB / "search_engine/indexes", WEB / "search_engine/indexes_1k"):
                (root / asset).mkdir(parents=True)
            with patch("benchmark.webshop_official_reference.ROOT", root):
                record = prepare(root / "8b", model, "grpo", "train", "paper8", "catalog1k", "8b", 150, 10)
            source = Path(record["source_directory"])
            changed = {r["path"] for r in record["runtime_compatibility_overlays"] if r["upstream_sha256"]}
            self.assertEqual(changed, {"verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py", "verl/workers/sharding_manager/fsdp_vllm.py"})
            from benchmark.webshop_official_reference import sha256
            for row in record["runtime_compatibility_overlays"]:
                self.assertEqual(sha256(source / row["path"]), row["local_sha256"])
                ast.parse((source / row["path"]).read_text())
            for name, info in self.manifest["files"].items():
                if name not in changed:
                    self.assertEqual(sha256(source / name), info["sha256"], name)

    def test_4b_real_shell_and_hydra_config_keep_original_method_settings(self):
        # Resolve the actual original shell command, including its trailing $@,
        # so malformed Hydra additions/quoting fail here before a GPU run.
        with tempfile.TemporaryDirectory() as tmp:
            binary_dir = Path(tmp)
            recorder = binary_dir / "python3"
            recorder.write_text(f"#!{sys.executable}\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n")
            recorder.chmod(0o755)
            for method in EXAMPLES:
                changes = overrides(self.directory / "4b run", Path("/models/Qwen3-4B"),
                                    "train", "paper8", "4b", 150, 10)
                process = subprocess.run(["bash", "-c", render_script(self.source, method), "official",
                                          *[f"{k}={json.dumps(v)}" for k, v in changes.items()]],
                    text=True, env={**os.environ, "PATH": str(binary_dir) + os.pathsep + os.environ["PATH"]},
                    capture_output=True, check=True)
                expanded = json.loads(process.stdout)
                expected_entry = {"grpo": "main_ppo", "gigpo": "main_ppo", "sdar": "main_sdar", "rlsd": "main_rlsd"}[method]
                self.assertEqual(expanded[1], "verl.trainer." + expected_entry)
                with initialize_config_dir(config_dir=str(self.source / "verl/trainer/config"), version_base=None):
                    cfg = compose(config_name="ppo_trainer", overrides=expanded[2:])
                self.assertEqual(cfg.actor_rollout_ref.model.path, "/models/Qwen3-4B")
                self.assertEqual(cfg.trainer.n_gpus_per_node, 8)
                self.assertEqual(cfg.trainer.total_training_steps, 150)
                self.assertEqual(cfg.trainer.save_freq, 10)
                self.assertEqual(cfg.trainer.max_actor_ckpt_to_keep, 2)
                self.assertEqual(cfg.trainer.resume_mode, "disable")
                self.assertFalse(cfg.trainer.val_only)
                self.assertEqual(cfg.data.train_batch_size, 16)
                self.assertEqual(cfg.env.rollout.n, 8)
                self.assertEqual(cfg.env.max_steps, 15)
                self.assertEqual(cfg.actor_rollout_ref.actor.ppo_mini_batch_size, 64)
                self.assertEqual(cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu, 4)
                self.assertEqual(cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu, 8)
                self.assertEqual(cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu, 8)
                self.assertEqual(cfg.actor_rollout_ref.rollout.gpu_memory_utilization, .5)
                self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                if method == "gigpo":
                    self.assertFalse(cfg.actor_rollout_ref.actor.use_kl_loss)
                    self.assertEqual(cfg.algorithm.gamma, .95)
                    self.assertEqual(cfg.algorithm.gigpo.mode, "mean_norm")
                else:
                    self.assertEqual(cfg.actor_rollout_ref.actor.kl_loss_coef, .01)
                self.assertFalse(cfg.actor_rollout_ref.rollout.enforce_eager)
                if method == "sdar":
                    self.assertEqual(cfg.algorithm.sdar.sdar_coef, .01)
                    self.assertEqual(cfg.algorithm.sdar.gate_beta, 5.)

    def test_4b_model_guard_does_not_allow_untied_8b_or_wrong_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            cfg = {"model_type": "qwen3", "hidden_size": 2560,
                   "num_hidden_layers": 36, "tie_word_embeddings": True}
            (model / "config.json").write_text(json.dumps(cfg))
            (model / "fixture.safetensors").touch()
            check_model(model, "4b")
            with self.assertRaises(ValueError):
                check_model(model)  # Never silently pass 4B as a 1.7B reference.
            cfg.update(hidden_size=4096, tie_word_embeddings=False)
            (model / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                check_model(model, "4b")

    def test_production_manifest_guard_rejects_wrong_data_or_large_index(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "analysis/webshop_data_manifest.json").read_text())
        contract = json.loads((root / "analysis/webshop_published_data_contract_20261015.json").read_text())
        validate_matched_data_manifest(manifest, contract)
        for field, bad_value in (("num_docs", 1181370), ("exact_contents_matches", 999),
                                 ("contents_mismatch_count", 1), ("missing_ids", ["missing"])):
            bad = deepcopy(manifest)
            bad["index_content_audit"]["probe"][field] = bad_value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_matched_data_manifest(bad, contract)
        bad = deepcopy(manifest)
        bad["files"]["items_shuffle_1000.json"]["sha256"] = "different catalog"
        with self.assertRaisesRegex(ValueError, "Data differs"):
            validate_matched_data_manifest(bad, contract)

    def test_pair_shell_selects_both_methods_and_stops_on_failed_data_check(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            conda = directory / "conda.sh"
            conda.write_text("conda() { return 0; }\n")
            recorder = directory / "python"
            recorder.write_text(f'''#!{sys.executable}
import json, os, pathlib, subprocess, sys
args = sys.argv[1:]
if args[:2] == ['-u', '-m']:
    if args[2] == 'benchmark.webshop_data_manifest':
        data = json.loads(pathlib.Path({str(root / 'analysis/webshop_data_manifest.json')!r}).read_text())
        if os.environ.get('PAIR_TEST_BAD_INDEX'):
            data['index_content_audit']['probe']['num_docs'] = 1181370
        pathlib.Path(args[args.index('--output')+1]).write_text(json.dumps(data))
    else:
        with open(os.environ['PAIR_TEST_RECORD'], 'a') as out:
            out.write(json.dumps(args) + '\\n')
else:
    sys.exit(subprocess.call([{sys.executable!r}, *args]))
''')
            recorder.chmod(0o755)
            record = directory / "calls.jsonl"
            environment = {**os.environ, "PATH": str(directory) + os.pathsep + os.environ["PATH"],
                           "WEBSHOP_CONDA_SH": str(conda), "MODELS_ROOT": "/models with space",
                           "PAIR_TEST_RECORD": str(record)}
            for size, wrapper in (("1.7b", "run_1p7b_grpo_sdar.sh"), ("4b", "run_4b_grpo_sdar.sh")):
                output = directory / (size + " run")
                command = ["bash", str(root / "examples/webshop_comparison" / wrapper),
                           "--output-root", str(output)]
                result = subprocess.run(command, env=environment, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                calls = [json.loads(line) for line in record.read_text().splitlines()][-2:]
                self.assertEqual([args[args.index("--method")+1] for args in calls], ["grpo", "sdar"])
                for args in calls:
                    for key, value in (("--mode", "train"), ("--model-size", size),
                                       ("--retrieval", "catalog1k"), ("--training-steps", "150"),
                                       ("--layout", "paper8")):
                        self.assertEqual(args[args.index(key)+1], value)
                    self.assertIn("--execute", args)
                before = record.read_text()
                self.assertNotEqual(subprocess.run(command, env=environment, capture_output=True).returncode, 0)
                self.assertEqual(record.read_text(), before)  # Existing run cannot be reused.
                bad_command = command[:-1] + [str(directory / (size + " bad index"))]
                failed = subprocess.run(bad_command, env={**environment, "PAIR_TEST_BAD_INDEX": "1"},
                                        capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("Matched 1k index content check did not pass", failed.stderr + failed.stdout)
                self.assertEqual(record.read_text(), before)  # No trainer launched after failed audit.

    def test_busy_gpu_is_rejected_without_killing_anything(self):
        with patch("benchmark.webshop_official_reference.subprocess.run") as run:
            run.return_value.stdout = "0, 51000\n1, 51000\n"
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                check_free_gpus("0,1")
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], "nvidia-smi")

    def test_reject_untied_head_model_before_using_unpatched_upstream_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            cfg = {"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 28,
                   "tie_word_embeddings": True}
            (model / "config.json").write_text(json.dumps(cfg))
            (model / "fixture.safetensors").touch()
            check_model(model)  # Metadata validation only, no deserialization.
            cfg["tie_word_embeddings"] = False
            (model / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "Qwen3-1.7B"):
                check_model(model)

    def test_prepare_and_export_do_not_replace_live_source_or_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "analysis").mkdir()
            for asset in (WEB / "data", WEB / "search_engine/indexes"):
                (root / asset).mkdir(parents=True)
                (root / asset / "keep.txt").write_text("existing")
            output = root / "reference"
            with patch("benchmark.webshop_official_reference.ROOT", root):
                record = prepare(output, Path("/models/Qwen3-1.7B"), "sdar", "eval", "paper8")
                self.assertEqual(record["layout"], "paper8")
                self.assertTrue((output / "source" / WEB / "data").is_symlink())
                self.assertEqual((root / WEB / "data/keep.txt").read_text(), "existing")
                (output / "train.log").write_text(
                    repr('Initial validation metrics: {"val/success_rate": 0.125}') + "\n"
                    + 'step:0 - val/success_rate:0.125\n')
                (output / "exit.json").write_text('{"exit_code":0}')
                packet = json.loads(export_evidence(output).read_text())
                self.assertEqual(packet["exact_validation_snapshots"][0]["metrics"]["val/success_rate"], .125)
                self.assertEqual(packet["metric_rows"][0]["step"], 0)
                self.assertEqual(packet["exit"]["exit_code"], 0)

    def test_catalog1k_changes_only_isolated_index_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for asset in (WEB / "data", WEB / "search_engine/indexes", WEB / "search_engine/indexes_1k"):
                (root / asset).mkdir(parents=True)
                (root / asset / "keep.txt").write_text(asset.name)
            with patch("benchmark.webshop_official_reference.ROOT", root):
                original = prepare(root / "original", Path("/models/Qwen3-1.7B"), "grpo", "eval", "paper8")
                matched = prepare(root / "matched", Path("/models/Qwen3-1.7B"), "grpo", "eval", "paper8", "catalog1k")
            path = WEB / "search_engine/indexes"
            self.assertEqual((root / "original/source" / path).resolve(), (root / path).resolve())
            self.assertEqual((root / "matched/source" / path).resolve(), (root / WEB / "search_engine/indexes_1k").resolve())
            self.assertFalse((root / path).is_symlink())
            self.assertEqual((root / path / "keep.txt").read_text(), "indexes")
            self.assertEqual(original["archive_sha256"], matched["archive_sha256"])
            # Ignore only run identity/path arguments when comparing commands.
            ignored = {"data.train_files", "data.val_files", "trainer.experiment_name", "trainer.default_local_dir"}
            self.assertEqual({k: v for k, v in original["trailing_overrides"].items() if k not in ignored},
                             {k: v for k, v in matched["trailing_overrides"].items() if k not in ignored})
            for name, info in self.manifest["files"].items():
                self.assertEqual((root / "original/source" / name).read_bytes(), (root / "matched/source" / name).read_bytes())

    def test_catalog1k_requires_existing_small_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / WEB / "data").mkdir(parents=True)
            (root / WEB / "search_engine/indexes").mkdir(parents=True)
            with patch("benchmark.webshop_official_reference.ROOT", root), self.assertRaises(FileNotFoundError):
                prepare(root / "matched", Path("/models/Qwen3-1.7B"), "grpo", "eval", "paper8", "catalog1k")


if __name__ == "__main__":
    unittest.main()
