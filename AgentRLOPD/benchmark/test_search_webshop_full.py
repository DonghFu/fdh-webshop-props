"""Validate the common full-run budget for Search-QA and WebShop."""

from pathlib import Path
import unittest

from benchmark.search_webshop_full import OUTPUT_ROOTS, full_training_command
from benchmark.search_webshop_example_recipe import EXAMPLE_SCRIPTS
from benchmark.search_webshop_smoke import METHODS


class SearchWebshopFullCommandsTest(unittest.TestCase):
    def test_each_task_has_its_own_checkpoint_root(self):
        self.assertEqual(OUTPUT_ROOTS["search"].name, "search_comparison")
        self.assertEqual(OUTPUT_ROOTS["webshop"].name, "webshop_comparison")

    def test_full_budget_and_method_identity(self):
        for task in ("search", "webshop"):
            for size in ("4b", "8b"):
                for method in METHODS:
                    with self.subTest(task=task, size=size, method=method):
                        command = full_training_command(task, size, method, Path("/tmp/full"),
                                                        Path("/tmp/train.parquet"), Path("/tmp/test.parquet"))
                        opts = dict(item.split("=", 1) for item in command if "=" in item)
                        self.assertEqual(len(opts), len(command) - 3)
                        self.assertFalse(any("$" in item for item in command))
                        self.assertEqual(opts["trainer.total_training_steps"], "150")
                        self.assertEqual(opts["trainer.save_freq"], "10")
                        self.assertEqual(opts["data.max_response_length"], "512")
                        self.assertEqual(opts["env.rollout.n"],
                                         "5" if task == "search" and method == "gigpo" else "8")
                        self.assertEqual(opts["trainer.n_gpus_per_node"], "4")
                        self.assertEqual(opts["trainer.project_name"], f"{task}_comparison")
                        self.assertEqual(opts["env.env_name"], "search" if task == "search" else "Webshop")
                        if task == "webshop":
                            self.assertEqual(opts["trainer.total_epochs"], "150")
                        if task == "webshop":
                            self.assertEqual(opts["env.webshop.use_small"], "False")
                        else:
                            self.assertEqual(opts["+env.search.max_workers"], "8")
                        if method == "stepopsd":
                            self.assertEqual(opts["trainer.save_freq"],
                                             opts["+algorithm.step_opsd.stale_refresh_steps"])

    def test_example_method_settings_survive_path_and_memory_adaptation(self):
        for task in ("search", "webshop"):
            for method in EXAMPLE_SCRIPTS[task]:
                with self.subTest(task=task, method=method):
                    command = full_training_command(task, "4b", method, Path("/tmp/full"),
                                                    Path("/tmp/train.parquet"), Path("/tmp/test.parquet"))
                    opts = dict(item.split("=", 1) for item in command[3:])
                    self.assertEqual(opts["data.train_files"], "/tmp/train.parquet")
                    self.assertEqual(opts["actor_rollout_ref.model.path"].split("/")[-1], "Qwen3-4B")
                    self.assertEqual(opts["+data.apply_chat_template_kwargs.enable_thinking"], "False")
                    if method == "gigpo":
                        self.assertEqual(opts["algorithm.gigpo.mode"],
                                         "mean_std_norm" if task == "search" else "mean_norm")
                        self.assertEqual(opts["actor_rollout_ref.actor.use_kl_loss"],
                                         "True" if task == "search" else "False")
                    if method == "sdar":
                        self.assertEqual(opts["+algorithm.sdar.gate_beta"], "5.0")


if __name__ == "__main__":
    unittest.main()
