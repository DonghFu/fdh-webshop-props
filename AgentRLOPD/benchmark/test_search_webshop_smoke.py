"""Check the 24 Search/WebShop smoke commands before allocating GPUs."""

from pathlib import Path
import unittest

from benchmark.search_webshop_smoke import ENTRY, METHODS, retriever_command, training_command


class SearchWebshopSmokeCommandsTest(unittest.TestCase):
    def test_retriever_matches_example_gpu_mode(self):
        cmd = retriever_command(Path("/tmp/search"), Path("/tmp/e5"), 12345)
        self.assertIn("--faiss_gpu", cmd)
        self.assertEqual(cmd[cmd.index("--index_path") + 1], "/tmp/search/e5_Flat.index")
        self.assertEqual(cmd[cmd.index("--port") + 1], "12345")

    def test_method_and_gpu_configuration(self):
        for task in ("search", "webshop"):
            for size in ("4b", "8b"):
                for method in METHODS:
                    with self.subTest(task=task, size=size, method=method):
                        cmd = training_command(task, size, Path("/tmp/smoke"),
                                               Path("/tmp/train.parquet"), Path("/tmp/test.parquet"),
                                               method=method)
                        opts = dict(item.split("=", 1) for item in cmd if "=" in item)
                        self.assertEqual(cmd[2], ENTRY[method])
                        batch = int(opts["data.train_batch_size"])
                        gpus = int(opts["trainer.n_gpus_per_node"]) * int(opts["trainer.nnodes"])
                        self.assertEqual(batch * int(opts.get("actor_rollout_ref.rollout.n", 1)) % gpus, 0)
                        self.assertEqual(opts["algorithm.adv_estimator"],
                                         "gigpo" if method == "gigpo" else "grpo")
                        self.assertEqual(opts["env.env_name"], "search" if task == "search" else "Webshop")
                        if method == "stepopsd":
                            self.assertEqual(opts["trainer.save_freq"],
                                             opts["+algorithm.step_opsd.stale_refresh_steps"])
                        if method in {"rlsd", "sdar", "agentopsd"}:
                            self.assertIn(f"+algorithm.{('opsd' if method == 'agentopsd' else method)}.skills_dir",
                                          opts)

    def test_diagnostic_captures_longer_rollouts_without_changing_smoke_default(self):
        args = ("webshop", "8b", Path("/tmp/diagnostic"),
                Path("/tmp/train.parquet"), Path("/tmp/test.parquet"))
        standard = training_command(*args, method="grpo")
        diagnostic = training_command(*args, method="grpo", diagnose=True)
        self.assertIn("data.max_response_length=256", standard)
        self.assertNotIn("trainer.rollout_data_dir=/tmp/diagnostic/rollouts", standard)
        self.assertIn("data.max_response_length=512", diagnostic)
        self.assertIn("trainer.rollout_data_dir=/tmp/diagnostic/rollouts", diagnostic)


if __name__ == "__main__":
    unittest.main()
