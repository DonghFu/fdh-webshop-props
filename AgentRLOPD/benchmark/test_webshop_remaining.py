"""CPU checks of five remaining methods and pinned WebShop isolation."""
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from benchmark import webshop_remaining as launch
from benchmark import webshop_official_reference as reference
from analysis.export_training_refresh import identity


class RemainingTest(unittest.TestCase):
    def test_stable_rlsd_changes_optimizer_only_and_adds_readonly_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'stable'
            with patch.object(reference,'ROOT',self.root):
                record=launch.prepare_method(output,Path('/models/Qwen3-8B'),'rlsd',150,model_size='8b')
            source=Path(record['source_directory'])
            algorithm=(source/'verl/trainer/ppo/rlsd_utils.py').read_bytes()
            record=launch.apply_rlsd_stability(record,output,'8b')
            self.assertEqual(algorithm,(source/'verl/trainer/ppo/rlsd_utils.py').read_bytes())
            recorder=Path(tmp)/'python3'
            recorder.write_text(f'#!{sys.executable}\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n')
            recorder.chmod(0o755)
            result=subprocess.run(record['command'],cwd=source,text=True,capture_output=True,check=True,
                env={**os.environ,'PATH':tmp+os.pathsep+os.environ['PATH']})
            expanded=json.loads(result.stdout)
            with initialize_config_dir(config_dir=str(source/'verl/trainer/config'),version_base=None):
                cfg=compose(config_name='ppo_trainer',overrides=expanded[2:])
            self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr,3e-7)
            self.assertEqual(cfg.actor_rollout_ref.actor.kl_loss_coef,.02)
            self.assertEqual((cfg.algorithm.rlsd.rlsd_lambda,cfg.algorithm.rlsd.warmdown_steps,cfg.algorithm.rlsd.clip_eps),(.5,100,.2))
            self.assertEqual(cfg.actor_rollout_ref.rollout.val_kwargs.temperature,.4)
            self.assertEqual(cfg.trainer.total_training_steps,150)
            self.assertEqual(record['stability_profile'],'rlsd_8b_stable_v1')
            with self.assertRaises(ValueError):launch.apply_rlsd_stability(record,output,'4b')

    def test_validation_diagnostics_counts_real_outputs_without_mutation(self):
        from benchmark.webshop_validation_diagnostics import record_validation_outputs
        texts=['</think>'*5,'</think><action>search[red shoes]</action>','nothing']
        original=texts.copy()
        with tempfile.TemporaryDirectory() as tmp:
            record_validation_outputs(texts,tmp,150)
            row=json.loads((Path(tmp)/'format_diagnostics.jsonl').read_text())
        self.assertEqual(texts,original)
        self.assertEqual((row['response_count'],row['missing_action_count'],row['repeated_close_think_count']),(3,2,1))

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        for name in ("data", "search_engine/indexes", "search_engine/indexes_1k"):
            path = cls.root / reference.WEB / name
            path.mkdir(parents=True)
            (path / "untouched").write_text(name)
        cls.records = {}
        cls.scaled_records = {}
        # Keep the actual local trainer code as the overlay input; mock only
        # the shared external data/index root used by reference.prepare.
        with patch.object(reference, "ROOT", cls.root):
            for method in launch.METHODS:
                cls.records[method] = launch.prepare_method(cls.root / method,
                    Path("/models/Qwen3-1.7B"), method, 150)
            for size in ("4b", "8b"):
                for method in (launch.METHODS if size == "4b" else launch.ALL_METHODS):
                    cls.scaled_records[size, method] = launch.prepare_method(cls.root / f"{size}_{method}",
                        Path("/models") / reference.MODEL_PROFILES[size][0], method, 150, model_size=size)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pinned_environment_projection_rewards_and_assets_never_changed(self):
        manifest = json.loads((reference.VENDOR / "SDAR_29dcb12.manifest.json").read_text())
        for method, record in [*self.records.items(), *self.scaled_records.items()]:
            source = Path(record["source_directory"])
            for name, info in manifest["files"].items():
                if name.startswith(("agent_system/environments/", "agent_system/reward_manager/", "skills/webshop/")):
                    self.assertEqual(reference.sha256(source / name), info["sha256"], (method, name))
            self.assertEqual((source / reference.WEB / "search_engine/indexes").resolve(),
                             (self.root / reference.WEB / "search_engine/indexes_1k").resolve())
            self.assertFalse((self.root / reference.WEB / "search_engine/indexes").is_symlink())

    def test_4b_and_8b_real_commands_match_audited_recipe_with_only_resource_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Path(tmp) / "python3"
            recorder.write_text(f"#!{sys.executable}\nimport sys,json\nprint(json.dumps(sys.argv[1:]))\n")
            recorder.chmod(0o755)
            for (size, method), record in self.scaled_records.items():
                with self.subTest(size=size, method=method):
                    source = Path(record["source_directory"])
                    if method in launch.CUSTOM:
                        cfg = OmegaConf.load(source.parent / "resolved.yaml")
                    else:
                        result = subprocess.run(record["command"], cwd=source, text=True, capture_output=True, check=True,
                            env={**os.environ, "PATH": tmp + os.pathsep + os.environ["PATH"]})
                        expanded = json.loads(result.stdout)
                        with initialize_config_dir(config_dir=str(source / "verl/trainer/config"), version_base=None):
                            cfg = compose(config_name="ppo_trainer", overrides=expanded[2:])
                    self.assertEqual(cfg.actor_rollout_ref.model.path, "/models/" + reference.MODEL_PROFILES[size][0])
                    self.assertEqual((cfg.trainer.n_gpus_per_node, cfg.trainer.total_training_steps), (8, 150))
                    self.assertEqual((cfg.data.train_batch_size, cfg.data.val_batch_size, cfg.env.rollout.n), (16, 128, 8))
                    self.assertEqual(cfg.actor_rollout_ref.actor.ppo_mini_batch_size, 64)
                    self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                    self.assertEqual(cfg.env.max_steps, 15)
                    self.assertTrue(cfg.env.webshop.use_small)
                    self.assertFalse(cfg.env.webshop.human_goals)
                    self.assertEqual(cfg.actor_rollout_ref.rollout.tensor_model_parallel_size, 2)
                    self.assertEqual(cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu, 1 if method == "esopd" else (4 if size == "4b" else 1))
                    self.assertEqual(cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu, 2 if method == "esopd" else (8 if size == "4b" else 2))
                    self.assertEqual(cfg.actor_rollout_ref.rollout.gpu_memory_utilization, .4 if method == "esopd" else (.5 if size == "4b" else .4))
                    self.assertEqual(cfg.actor_rollout_ref.rollout.enforce_eager, method == "esopd" or size == "8b")
                    self.assertEqual(record["model_size"], size)
                    if method == "gigpo":
                        self.assertEqual(cfg.algorithm.adv_estimator, "gigpo")
                        self.assertFalse(cfg.actor_rollout_ref.actor.use_kl_loss)
                    if method == "esopd":
                        self.assertEqual(cfg.algorithm.es_opd.forward_micro_batch_size, 1)
                        self.assertEqual(cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu, 2)
                        self.assertTrue(cfg.actor_rollout_ref.rollout.free_cache_engine)
                    if size == "8b":
                        self.assertEqual(len(record["runtime_compatibility_overlays"]), 4)
                        self.assertIn("require_loaded_output_head(model, loaded_params)",
                            (source / "verl/workers/sharding_manager/fsdp_vllm.py").read_text())
                        self.assertIn("configure_lm_head_compat(model_hf_config, engine_kwargs)",
                            (source / "verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py").read_text())
                        self.assertTrue((source / "verl/utils/vllm_compat_worker.py").is_file())
                    else:
                        self.assertEqual(record["runtime_compatibility_overlays"], [])

    def test_4b_append_requires_4b_controls_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data_manifest.json").write_bytes((launch.ROOT / "analysis/webshop_data_manifest.json").read_bytes())
            baseline = root / "grpo"
            baseline.mkdir()
            record = {"model_size": "4b", "retrieval_profile": "catalog1k", "upstream_commit": "29dcb12a55d8fc17ba6ae03fd0a69048f43051f3"}
            (baseline / "reference.json").write_text(json.dumps(record))
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            launch.validate_existing_root(root, list(launch.METHODS), "4b")
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            with self.assertRaisesRegex(ValueError, "not the matched 8B"):
                launch.validate_existing_root(root, list(launch.METHODS), "8b")
            (root / "gigpo").mkdir()
            with self.assertRaises(FileExistsError):
                launch.validate_existing_root(root, list(launch.METHODS), "4b")

    def test_custom_commands_resolve_real_isolated_configs_and_match_common_recipe(self):
        for method in launch.CUSTOM:
            with self.subTest(method=method):
                record = self.records[method]
                command = record["command"]
                cfg = OmegaConf.load(self.root / method / "resolved.yaml")
                with initialize_config_dir(config_dir=str(Path(record["source_directory"]) / "verl/trainer/config"), version_base=None):
                    actual = compose(config_name="es_opd" if method == "esopd" else "ppo_trainer", overrides=command[4:])
                self.assertEqual(OmegaConf.to_container(actual, resolve=True), OmegaConf.to_container(cfg, resolve=True))
                self.assertEqual(len(command[4:]), len({a.split("=", 1)[0].lstrip("+") for a in command[4:]}))
                self.assertEqual(cfg.trainer.total_training_steps, 150)
                self.assertEqual(cfg.trainer.n_gpus_per_node, 8)
                self.assertEqual(cfg.trainer.save_freq, 10)
                self.assertEqual(cfg.trainer.max_actor_ckpt_to_keep, 2)
                self.assertEqual(cfg.trainer.test_freq, 5)
                self.assertEqual(cfg.trainer.resume_mode, "disable")
                self.assertEqual(cfg.data.train_batch_size, 16)
                self.assertEqual(cfg.data.val_batch_size, 128)
                self.assertEqual(cfg.env.rollout.n, 8)
                self.assertEqual(cfg.env.max_steps, 15)
                self.assertTrue(cfg.env.webshop.use_small)
                self.assertFalse(cfg.env.webshop.human_goals)
                self.assertEqual(cfg.actor_rollout_ref.actor.ppo_mini_batch_size, 64)
                self.assertEqual(cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu, 1 if method == "esopd" else 8)
                self.assertEqual(cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu, 2 if method == "esopd" else 16)
                self.assertEqual(cfg.actor_rollout_ref.rollout.enforce_eager, method == "esopd")
                self.assertEqual(cfg.actor_rollout_ref.rollout.free_cache_engine, method == "esopd")
                self.assertEqual(cfg.actor_rollout_ref.rollout.gpu_memory_utilization, .4 if method == "esopd" else .6)
                if method == "stepopsd":
                    self.assertEqual(cfg.algorithm.step_opsd.stale_refresh_steps, cfg.trainer.save_freq)
                    self.assertEqual(cfg.algorithm.step_opsd.mix_lambda, .2)
                elif method == "agentopsd":
                    self.assertEqual(cfg.algorithm.opsd.group_prior_source, "episode_success")
                    self.assertEqual(cfg.algorithm.opsd.granularity, "token")
                    self.assertTrue(cfg.algorithm.opsd.belief_mult)
                    self.assertTrue(cfg.algorithm.opsd.signed)
                else:
                    self.assertEqual(cfg.algorithm.es_opd.divergence, "fkl")
                    self.assertEqual(cfg.algorithm.es_opd.coef, .001)
                    self.assertTrue(cfg.algorithm.es_opd.reuse_distribution_forward)
                    self.assertEqual(cfg.algorithm.es_opd.forward_micro_batch_size, 1)
                    self.assertEqual(cfg.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu, 2)
                    self.assertFalse(cfg.algorithm.es_opd.successful_episodes_only)
                self.assertEqual(record["implementation"], "local_method_overlay")
                self.assertTrue(record["local_overlays"])

    def test_import_locations_are_fully_isolated_including_custom_methods(self):
        import os
        for record in self.records.values():
            source = Path(record["source_directory"])
            reference.inspect_module_sources(source, {**os.environ, "PYTHONPATH": str(source)})

    def test_bad_data_audit_stops_all_methods_before_prepare_or_gpu_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            args = SimpleNamespace(output_root=root, methods=list(launch.METHODS), steps=150, execute=True)
            with patch.object(reference, "check_model"), patch.object(reference, "check_free_gpus"), \
                 patch.object(launch.subprocess, "run", side_effect=RuntimeError("bad audit")), \
                 patch.object(launch, "prepare_method") as prepare:
                with self.assertRaisesRegex(RuntimeError, "bad audit"):
                    launch.run(args)
                prepare.assert_not_called()

    def test_nonempty_or_existing_root_cannot_be_reused(self):
        args = SimpleNamespace(output_root=self.root, methods=["gigpo"], steps=150, execute=True)
        with patch.object(reference, "check_model") as check:
            with self.assertRaises(FileExistsError):
                launch.run(args)
            check.assert_not_called()

    def test_append_preserves_baselines_manifest_and_previous_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original_manifest = (launch.ROOT / "analysis/webshop_data_manifest.json").read_bytes()
            (root / "data_manifest.json").write_bytes(original_manifest)
            (root / "launch.log").write_text("old launch")
            (root / "completed.json").write_text("old completion")
            for method in ("grpo", "sdar"):
                folder = root / method
                folder.mkdir()
                (folder / "reference.json").write_text(json.dumps({"model_size": "1.7b", "retrieval_profile": "catalog1k",
                    "upstream_commit": "29dcb12a55d8fc17ba6ae03fd0a69048f43051f3"}))
                (folder / "train.log").write_text("old results")
            original = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            args = SimpleNamespace(output_root=root, methods=["gigpo", "rlsd"], steps=150, execute=True, append=True)
            def audit(command, **kwargs):
                Path(command[-1]).write_bytes(original_manifest)
            with patch.object(reference, "check_model"), patch.object(reference, "check_free_gpus"), \
                 patch.object(launch.subprocess, "run", side_effect=audit), \
                 patch.object(launch, "prepare_method", side_effect=lambda output, model, method, steps: {"method": method}), \
                 patch.object(reference, "execute") as execute, patch.object(reference, "export_evidence"):
                launch.run(args)
                self.assertEqual(execute.call_count, 2)
            self.assertTrue(list(root.glob("data_manifest_remaining_*.json")))
            self.assertTrue(list(root.glob("remaining_completed_*.json")))
            self.assertEqual(original, {p: p.read_bytes() for p in original})
            (root / "gigpo").mkdir()
            with self.assertRaises(FileExistsError):
                launch.validate_existing_root(root, ["gigpo", "rlsd"])
            changed = json.loads((root / "grpo/reference.json").read_text())
            changed["model_size"] = "4b"
            (root / "grpo/reference.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "not the matched 1.7B"):
                launch.validate_existing_root(root, ["esopd"])

    def test_serial_execution_exports_each_run_and_stops_after_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "new"
                args = SimpleNamespace(output_root=root, methods=list(launch.METHODS), steps=150, execute=True)
                def audit(*args, **kwargs):
                    (root / "data_manifest.json").write_text('{}')
                def prepare(output, model, method, steps):
                    return {"method": method}
                outcomes = [None, None, RuntimeError("failed third method")] if fail else [None] * 5
                with patch.object(reference, "check_model"), patch.object(reference, "check_free_gpus"), \
                     patch.object(launch.subprocess, "run", side_effect=audit), \
                     patch.object(reference, "validate_matched_data_manifest"), \
                     patch.object(launch, "prepare_method", side_effect=prepare), \
                     patch.object(reference, "execute", side_effect=outcomes) as execute, \
                     patch.object(reference, "export_evidence") as export:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "failed third"):
                            launch.run(args)
                        self.assertEqual(execute.call_count, 3)
                        self.assertIn("failed third", export.call_args.args[1])
                        self.assertFalse((root / "completed.json").exists())
                    else:
                        launch.run(args)
                        self.assertEqual(execute.call_count, 5)
                        self.assertTrue((root / "completed.json").exists())
                    self.assertEqual(export.call_count, execute.call_count)
                    self.assertEqual([c.args[0]["method"] for c in execute.call_args_list],
                                     list(launch.METHODS[:execute.call_count]))

    def test_collector_keeps_adapted_method_provenance_separate(self):
        for method, record in self.records.items():
            _, _, _, protocol, _ = identity(self.root / method, {"reference.json": record}, {}, False)
            self.assertEqual(protocol, "matched_catalog1k_adapted" if method in launch.CUSTOM else "official_catalog1k")


if __name__ == "__main__":
    unittest.main()
