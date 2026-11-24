"""Validate the 14 launch recipes and safe shell execution without GPUs."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf

from benchmark.search_webshop_example_recipe import _example_command
from benchmark.webshop_matrix import (
    METHODS, build_command, catalog_files, code_revision, render_script, resolve_config, run_one, source_for, verify_resume,
)


class WebshopRecipesTest(unittest.TestCase):
    def test_revision_from_development_without_git_checkout(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch("benchmark.webshop_matrix.ROOT", Path(tmp)), \
             patch.dict("os.environ", {"WEBSHOP_CODE_REVISION": ""}), \
             patch("subprocess.check_output", side_effect=AssertionError("Git forbidden")):
            self.assertIsNone(code_revision())
            stamp = Path(tmp) / ".webshop_code_revision"
            stamp.write_text("a" * 40 + "\n")
            self.assertEqual(code_revision(), "a" * 40)
            with patch.dict("os.environ", {"WEBSHOP_CODE_REVISION": "b" * 40}):
                self.assertEqual(code_revision(), "b" * 40)

    def test_all_configs_and_generated_shells(self):
        for size in ("4b", "8b"):
            for method in METHODS:
                with self.subTest(size=size, method=method):
                    command = build_command(size, method, Path("/tmp/webshop experiment"), seed=3)
                    config = resolve_config(command, method)
                    self.assertEqual(config.trainer.n_gpus_per_node, 8)
                    self.assertEqual(config.actor_rollout_ref.rollout.tensor_model_parallel_size, 2)
                    self.assertEqual(config.env.env_name, "Webshop")
                    self.assertTrue(config.env.webshop.use_small)
                    self.assertNotIn("pool_size", config.env.webshop)
                    self.assertNotIn("init_parallelism", config.env.webshop)
                    self.assertEqual(config.env.seed, 3)
                    self.assertFalse(config.data.apply_chat_template_kwargs.enable_thinking)
                    self.assertEqual(config.trainer.total_training_steps, 150)
                    self.assertEqual(config.trainer.max_actor_ckpt_to_keep, 2)
                    self.assertTrue(config.actor_rollout_ref.actor.checkpoint.serial_rank_saves)
                    self.assertEqual(config.data.train_batch_size, 16)
                    self.assertEqual(config.data.val_batch_size, 128)
                    self.assertEqual(config.env.rollout.n, 8)
                    self.assertEqual(config.env.max_steps, 15)
                    self.assertEqual(config.data.max_prompt_length, 4096)
                    self.assertEqual(config.data.max_response_length, 512)
                    self.assertEqual(len(command[4:]), len({x.split("=", 1)[0] for x in command[4:]}))
                    script = render_script(command, method)
                    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
                    self.assertNotIn("pkill", script)
                    self.assertNotIn("http_proxy", script)

    def test_catalog_selection_keeps_full_budget_and_other_settings_identical(self):
        for size in ("4b", "8b"):
            for method in METHODS:
                with self.subTest(size=size, method=method):
                    default = resolve_config(build_command(size, method, Path("/tmp/catalog")), method)
                    full = resolve_config(build_command(size, method, Path("/tmp/catalog"), catalog="all"), method)
                    self.assertFalse(full.env.webshop.use_small)
                    full.env.webshop.use_small = True
                    self.assertEqual(OmegaConf.to_container(default, resolve=True),
                                     OmegaConf.to_container(full, resolve=True))
        self.assertEqual([p.name for p in catalog_files("1k")],
                         ["items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json"])
        self.assertEqual([p.name for p in catalog_files("all")],
                         ["items_shuffle.json", "items_ins_v2.json", "items_human_ins.json"])
        with self.assertRaises(ValueError):
            build_command("4b", "grpo", Path("/tmp/catalog"), catalog="typo")

    def test_preserves_source_algorithm_and_optimizer_settings(self):
        for method in METHODS[:-1]:
            _, variables, _, original = _example_command("webshop", method, source_path=source_for(method))
            expected = {}
            for arg in original:
                key, value = arg.split("=", 1)
                if key.startswith("algorithm.") or key.startswith("+algorithm.") or key in {
                    "actor_rollout_ref.actor.optim.lr", "actor_rollout_ref.actor.use_kl_loss",
                    "actor_rollout_ref.actor.kl_loss_coef", "actor_rollout_ref.actor.kl_loss_type",
                    "actor_rollout_ref.actor.ppo_mini_batch_size",
                }:
                    if key.endswith("skills_dir") or (method == "stepopsd" and key.startswith("+algorithm.sdar.")):
                        continue
                    for variable, replacement in variables.items():
                        value = value.replace("$" + variable, replacement)
                    expected[key] = value
            actual = dict(x.split("=", 1) for x in build_command("8b", method, Path("/tmp/full"))[4:])
            for key, value in expected.items():
                self.assertEqual(actual[key], value, (method, key))
        agent = resolve_config(build_command("8b", "agentopsd", Path("/tmp/full")), "agentopsd")
        self.assertEqual(agent.algorithm.opsd.granularity, "token")

    def test_esopd_route_and_step_teacher_refresh(self):
        esopd = resolve_config(build_command("8b", "esopd", Path("/tmp/full")), "esopd")
        cfg = esopd.algorithm.es_opd
        self.assertEqual((cfg.routing, cfg.divergence, cfg.schedule), ("quadrant", "fkl", "fixed"))
        self.assertEqual(cfg.coef, .001)
        self.assertEqual(cfg.aux_normalization, "weight_sum")
        self.assertTrue(cfg.reuse_distribution_forward)
        self.assertTrue(cfg.policy_global_token_mean)
        step = resolve_config(build_command("8b", "stepopsd", Path("/tmp/full")), "stepopsd")
        self.assertNotIn("sdar", step.algorithm)
        self.assertEqual(step.trainer.save_freq, step.algorithm.step_opsd.stale_refresh_steps)

    def test_shell_passes_exact_arguments_and_eight_gpus(self):
        with tempfile.TemporaryDirectory(prefix="webshop quoted ") as tmp:
            out = Path(tmp)
            recorder = out / "record.py"
            recorder.write_text("import json, os, sys\nprint(json.dumps([sys.argv[1:], os.environ['CUDA_VISIBLE_DEVICES']]))\n")
            original = build_command("8b", "agentopsd", out)
            command = original[:1] + ["-u", str(recorder), "record"] + original[4:]
            result = subprocess.run(["bash"], input=render_script(command, "agentopsd"),
                                    text=True, capture_output=True, check=True)
            args, devices = json.loads(result.stdout)
            self.assertEqual(args, ["record"] + original[4:])
            self.assertEqual(devices, "0,1,2,3,4,5,6,7")

    def test_resume_requires_complete_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            original = resolve_config(build_command("4b", "grpo", output), "grpo")
            OmegaConf.save(original, output / "resolved.yaml", resolve=True)
            resume = resolve_config(build_command("4b", "grpo", output, resume=True), "grpo")
            with self.assertRaises(FileNotFoundError):
                verify_resume(output, resume)
            (output / "latest_checkpointed_iteration.txt").write_text("10")
            ckpt = output / "global_step_10"
            (ckpt / "actor").mkdir(parents=True)
            for rank in range(8):
                for kind in ("model", "optim", "extra_state"):
                    (ckpt / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"placeholder")
            (ckpt / "data.pt").write_bytes(b"placeholder")
            verify_resume(output, resume)
            different_catalog = resolve_config(build_command("4b", "grpo", output, resume=True, catalog="all"), "grpo")
            with self.assertRaisesRegex(ValueError, "catalog"):
                verify_resume(output, different_catalog)
            resume.actor_rollout_ref.actor.optim.lr = 2e-6
            with self.assertRaises(ValueError):
                verify_resume(output, resume)

    def test_launcher_logs_failure_and_fresh_resume_creates_original_provenance(self):
        for exit_code in (0, 7):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(model="4b", output_root=Path(tmp), seed=0,
                                       steps=150, resume=True, dry_run=False, catalog="1k")

                def fake_trainer(*positional, **kwargs):
                    real = build_command(*positional, **kwargs)
                    return real[:2] + ["-c", f"print('fake training output'); raise SystemExit({exit_code})"] + real[4:]

                with patch("benchmark.webshop_matrix.build_command", side_effect=fake_trainer), \
                     patch("benchmark.webshop_matrix.preflight"), \
                     patch.dict("os.environ", {"WEBSHOP_CODE_REVISION": "a" * 40}), \
                     patch("subprocess.check_output", side_effect=AssertionError("Git forbidden")), \
                     patch("benchmark.search_webshop_full.prepare_webshop_data"):
                    if exit_code:
                        with self.assertRaises(RuntimeError):
                            run_one(args, "grpo")
                    else:
                        run_one(args, "grpo")
                output = Path(tmp) / "grpo_webshop_4b_s0_full_script"
                self.assertEqual((output / "train.log").read_text().strip(), "fake training output")
                self.assertTrue((output / "resolved.yaml").is_file())
                self.assertFalse(json.loads((output / "launch.json").read_text())["resume"])
                self.assertEqual(json.loads((output / "launch.json").read_text())["git_commit"], "a" * 40)
                self.assertEqual(json.loads((output / "launch.json").read_text())["catalog"], "1k")
                self.assertTrue(json.loads((output / "launch.json").read_text())["use_small"])
                self.assertEqual((output / "completed.json").exists(), exit_code == 0)
                self.assertEqual((output / "failed.json").exists(), exit_code != 0)
                if not exit_code:
                    args.catalog = "all"
                    with self.assertRaisesRegex(ValueError, "catalog"):
                        run_one(args, "grpo")


if __name__ == "__main__":
    unittest.main()
