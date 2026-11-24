"""CPU-only configuration checks before expensive server smoke runs."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.alfworld_matrix import METHODS, MODELS, build_command, execute, run_dir
from benchmark.alfworld_example_recipe import EXAMPLES, _example_args, render_example_script
from benchmark.alfworld_matrix import ROOT


def arguments(command):
    return {item.split("=", 1)[0].lstrip("+"): json.loads(item.split("=", 1)[1])
            for item in command[3:]}


class MatrixConfigurationTest(unittest.TestCase):
    def test_all_methods_share_full_panel_and_budget(self):
        for size in MODELS:
            for method in METHODS:
                with self.subTest(size=size, method=method):
                    _, cmd = build_command(method, size, "full", 0)
                    cfg = arguments(cmd)
                    self.assertEqual(cfg["data.val_batch_size"], 128)
                    self.assertTrue(cfg["env.alfworld.fixed_eval"])
                    self.assertEqual(cfg["env.alfworld.eval_panel_seed"], 1000)
                    self.assertEqual(cfg["trainer.total_training_steps"], 150)
                    self.assertEqual(cfg["env.rollout.n"], 8)
                    self.assertEqual(cfg["actor_rollout_ref.actor.kl_loss_coef"], .01)
                    self.assertEqual(cfg["trainer.default_local_dir"], str(run_dir(method, size, "full", 0)))

    def test_methods_are_distinct(self):
        configs = {method: arguments(build_command(method, "4b", "full", 0)[1]) for method in METHODS}
        self.assertEqual(configs["gigpo"]["algorithm.adv_estimator"], "gigpo")
        self.assertEqual(configs["grpo"]["algorithm.adv_estimator"], "grpo")
        self.assertIn("algorithm.rlsd.rlsd_lambda", configs["rlsd"])
        self.assertIn("algorithm.sdar.sdar_coef", configs["sdar"])
        self.assertIn("algorithm.step_opsd.stale_refresh_steps", configs["stepopsd"])
        self.assertIn("algorithm.opsd.belief_mult", configs["agentopsd"])
        self.assertEqual(configs["seed"]["algorithm.adv_estimator"], "seed")
        self.assertIn("seed-sft", configs["seed"]["actor_rollout_ref.model.path"])

    def test_step_smoke_uses_refresh_cadence(self):
        cfg = arguments(build_command("stepopsd", "4b", "smoke", 0)[1])
        self.assertEqual(cfg["trainer.save_freq"], cfg["algorithm.step_opsd.stale_refresh_steps"])

    def test_example_method_parameters_are_inherited(self):
        for method in ("grpo", "gigpo", "rlsd", "sdar", "agentopsd"):
            with self.subTest(method=method):
                _, variables, entry, source_args = _example_args(ROOT, method)
                _, command = build_command(method, "4b", "full", 0)
                config = arguments(command)
                self.assertEqual(command[2], entry)
                for arg in source_args:
                    if arg == "$@":
                        continue
                    key, value = arg.split("=", 1)
                    name = key.lstrip("+")
                    if name.startswith(("algorithm.", "actor_rollout_ref.actor.optim.")):
                        for variable, replacement in variables.items():
                            value = value.replace(f"${variable}", replacement)
                        if name.endswith("skills_dir"):
                            self.assertEqual(config[name], str(ROOT / value))
                        else:
                            try:
                                expected = json.loads(value.lower())
                            except ValueError:
                                expected = value
                            self.assertEqual(config[name], expected)
                self.assertEqual(config["trainer.test_freq"], 5)
                self.assertTrue(str(run_dir(method, "4b", "full", 0)).endswith("_script"))

    def test_adapted_shell_scripts_keep_setup_and_run_trainer(self):
        for method in EXAMPLES:
            with self.subTest(method=method):
                _, command = build_command(method, "4b", "full", 0)
                script = render_example_script(ROOT, method, command)
                self.assertIn("set -eo pipefail", script)
                self.assertIn(command[2], script)
                self.assertNotIn("WANDB_API_KEY=your_key_here", script)
                self.assertNotIn("$HOME/data/alfworld", script)
                self.assertNotIn("examples.data_preprocess.prepare \\", script)
                if method == "gigpo":
                    self.assertIn("export VLLM_ATTENTION_BACKEND=FLASH_ATTN", script)
                    self.assertNotIn("VLLM_ATTENTION_BACKEND=XFORMERS", script)
                subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    def test_gigpo_resume_uses_qwen3_attention_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"VLLM_ATTENTION_BACKEND": "XFORMERS"}):
                with patch("benchmark.alfworld_matrix.subprocess.Popen") as launch:
                    launch.return_value.stdout = []
                    launch.return_value.wait.return_value = 0
                    result = execute(ROOT, ["python", "-m", "verl.trainer.main_ppo"],
                                     Path(directory) / "resume.log", "gigpo")
                    self.assertEqual(result, 0)
                    self.assertEqual(launch.call_args.kwargs["env"]["VLLM_ATTENTION_BACKEND"],
                                     "FLASH_ATTN")

    def test_generated_sdar_script_passes_its_method_parameters_to_trainer(self):
        _, command = build_command("sdar", "4b", "full", 0)
        script = render_example_script(ROOT, "sdar", command)
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            (temporary / "launch.sh").write_text(script)
            stub = temporary / "python3"
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE_ARGS"\n')
            stub.chmod(0o755)
            capture = temporary / "arguments.txt"
            environment = {**os.environ, "PATH": f"{temporary}:{os.environ['PATH']}",
                           "ALFWORLD_DATA": directory, "CAPTURE_ARGS": str(capture)}
            subprocess.run(["bash", str(temporary / "launch.sh")], cwd=ROOT,
                           env=environment, capture_output=True, text=True, check=True)
            actual = capture.read_text().splitlines()
            self.assertEqual(actual[:2], ["-m", "verl.trainer.main_sdar"])
            self.assertIn("+algorithm.sdar.sdar_coef=0.01", actual)
            self.assertIn("trainer.n_gpus_per_node=8", actual)


if __name__ == "__main__":
    unittest.main()
