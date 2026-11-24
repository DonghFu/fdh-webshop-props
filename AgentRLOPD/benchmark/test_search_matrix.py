"""Check Search paper recipes, GPU split and owned retriever lifecycle on CPU."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from benchmark.search_matrix import METHODS as ALL_METHODS, main, paper_training_command, resolve, run
from benchmark.search_webshop_smoke import METHODS


class SearchMatrixTest(unittest.TestCase):
    def test_all_resolved_configs_match_across_scales_except_model_paths(self):
        from omegaconf import OmegaConf
        for method in ALL_METHODS:
            reference = None
            for size in ("1.7b", "4b", "8b"):
                with self.subTest(size=size, method=method):
                    command = paper_training_command(size, method, Path("/tmp/parity"), "http://127.0.0.1:8123/retrieve", seed=3)
                    self.assertEqual(len(command[3:]), len({item.split("=", 1)[0].lstrip("+") for item in command[3:]}))
                    cfg = resolve(command)
                    self.assertFalse(cfg.trainer.get("report_episode_metrics", False))
                    self.assertEqual(cfg.trainer.project_name, "search_comparison")
                    if method == "agentopsd":
                        self.assertEqual(cfg.algorithm.opsd.get("group_prior_source", "reward"), "reward")
                    value = OmegaConf.to_container(cfg, resolve=True)
                    value["actor_rollout_ref"]["model"]["path"] = "MODEL"
                    value["critic"]["model"]["tokenizer_path"] = "MODEL"
                    value["reward_model"]["model"]["input_tokenizer"] = "MODEL"
                    if reference is None:
                        reference = value
                    else:
                        self.assertEqual(value, reference)

    def test_episode_metrics_remain_opt_in_for_every_scale_and_method(self):
        for size in ("1.7b", "4b", "8b"):
            for method in ALL_METHODS:
                with self.subTest(size=size, method=method):
                    cfg = resolve(paper_training_command(size, method, Path("/tmp/episode"),
                        "http://127.0.0.1:8123/retrieve", episode_metrics=True))
                    self.assertTrue(cfg.trainer.report_episode_metrics)

    def test_cli_keeps_legacy_six_and_onep7_seven_defaults(self):
        for value, expected in [("1p7b", ALL_METHODS), ("1.7b", ALL_METHODS), ("4b", METHODS), ("8b", METHODS)]:
            with self.subTest(value=value), patch("sys.argv", ["search_matrix", "--model", value,
                "--output-root", "/tmp/absent", "--dry-run"]), patch("benchmark.search_matrix.run") as execute:
                main()
                args = execute.call_args.args[0]
                self.assertEqual(args.model, "1.7b" if value == "1p7b" else value)
                self.assertEqual(args.methods, list(expected))

    def test_twelve_configs_preserve_method_and_paper_budgets(self):
        for size in ("4b", "8b"):
            for method in METHODS:
                with self.subTest(size=size, method=method):
                    command = paper_training_command(size, method, Path("/tmp/output"), "http://127.0.0.1:8012/retrieve")
                    cfg = resolve(command)
                    self.assertEqual(len(command)-3, len({arg.split("=",1)[0] for arg in command[3:]}))
                    self.assertEqual(cfg.data.train_batch_size, 256 if method == "gigpo" else 128)
                    self.assertEqual(cfg.env.rollout.n, 5 if method == "gigpo" else 8)
                    self.assertEqual(cfg.data.max_prompt_length, 4096)
                    self.assertEqual(cfg.data.max_response_length, 512)
                    self.assertEqual(cfg.env.max_steps, 4)
                    self.assertEqual(cfg.actor_rollout_ref.actor.optim.lr, 1e-6)
                    self.assertEqual(cfg.actor_rollout_ref.actor.kl_loss_coef, .001 if method == "gigpo" else .01)
                    self.assertEqual(cfg.actor_rollout_ref.rollout.val_kwargs.temperature, .4)
                    self.assertTrue(cfg.actor_rollout_ref.rollout.val_kwargs.do_sample)
                    self.assertEqual(cfg.trainer.total_training_steps, 150)
                    self.assertEqual(cfg.trainer.n_gpus_per_node, 4)
                    self.assertTrue(cfg.trainer.log_progress)
                    self.assertEqual(cfg.env.search.max_workers, 8)
                    self.assertEqual(cfg.actor_rollout_ref.rollout.tensor_model_parallel_size, 2)
                    self.assertTrue(cfg.actor_rollout_ref.actor.checkpoint.serial_rank_saves)
                    self.assertFalse(cfg.data.apply_chat_template_kwargs.enable_thinking)
                    self.assertEqual(cfg.algorithm.adv_estimator, "gigpo" if method == "gigpo" else "grpo")
                    if method == "agentopsd":
                        self.assertEqual(cfg.actor_rollout_ref.actor.clip_ratio_high, .24)
                        self.assertEqual(cfg.algorithm.opsd.belief_decay_gamma, .95)
                        self.assertEqual(cfg.algorithm.opsd.mult_band, .2)
                        self.assertEqual(cfg.algorithm.opsd.warmdown_steps, -1)
                        self.assertTrue(cfg.algorithm.opsd.signed)
                    if method == "stepopsd":
                        self.assertEqual(cfg.trainer.save_freq, cfg.algorithm.step_opsd.stale_refresh_steps)
                        self.assertEqual(cfg.algorithm.step_opsd.warmdown_steps, 50)
                    if method == "sdar":
                        self.assertEqual(cfg.algorithm.sdar.sdar_coef, .01)
                        self.assertEqual(cfg.algorithm.sdar.gate_beta, 5.)
                    if method == "rlsd":
                        self.assertEqual(cfg.algorithm.rlsd.warmdown_steps, 100)

    def test_one_gpu_retriever_for_sequential_methods_and_cleanup_on_failure(self):
        for failing in (False, True):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(output_root=Path(tmp), model="8b", methods=["grpo", "sdar"],
                                       steps=150, seed=0, dry_run=False)
                retriever = Mock()
                retriever.poll.return_value = None
                with patch("benchmark.search_matrix.preflight"), patch("benchmark.search_matrix.check_idle_allocation"), \
                     patch("benchmark.search_matrix.dataset_profile", return_value={}), \
                     patch("benchmark.search_matrix.subprocess.Popen", return_value=retriever) as start, \
                     patch("benchmark.search_matrix.wait_for_retriever", return_value="http://127.0.0.1:8001/retrieve"), \
                     patch("benchmark.search_matrix.stream_training", side_effect=RuntimeError("training failed") if failing else None) as train:
                    if failing:
                        with self.assertRaisesRegex(RuntimeError, "training failed"):
                            run(args)
                        self.assertEqual(train.call_count, 1)
                        self.assertFalse((Path(tmp)/"sdar_search_8b_s0_full_paper").exists())
                        self.assertTrue((Path(tmp)/"grpo_search_8b_s0_full_paper/failed.json").exists())
                    else:
                        run(args)
                        self.assertEqual(train.call_count, 2)
                        self.assertTrue((Path(tmp)/"sdar_search_8b_s0_full_paper/completed.json").exists())
                    start.assert_called_once()
                    self.assertEqual(start.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "4,5,6,7")
                    self.assertIn("--faiss_gpu", start.call_args.args[0])
                    retriever.terminate.assert_called_once()
                    retriever.wait.assert_called_once_with(timeout=10)

    def test_nonempty_runs_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"grpo_search_4b_s0_full_paper"
            folder.mkdir()
            (folder/"train.log").write_text("keep")
            args = SimpleNamespace(output_root=Path(tmp), model="4b", methods=["grpo"], steps=150, seed=0, dry_run=False)
            with patch("benchmark.search_matrix.preflight") as check:
                with self.assertRaises(FileExistsError):
                    run(args)
                check.assert_not_called()
                self.assertEqual((folder/"train.log").read_text(), "keep")

    def test_interrupted_training_stops_only_owned_driver(self):
        from benchmark.search_webshop_full import stream_training
        child = Mock()
        child.stdout.__iter__ = Mock(side_effect=KeyboardInterrupt)
        with tempfile.TemporaryDirectory() as tmp, patch("benchmark.search_webshop_full.subprocess.Popen", return_value=child) as start:
            with self.assertRaises(KeyboardInterrupt):
                stream_training(["python", "train"], Path(tmp))
            child.terminate.assert_called_once()
            child.wait.assert_called_once_with(timeout=30)
            child.stdout.close.assert_called_once()
            self.assertEqual(start.call_args.kwargs["env"]["PYTHONUNBUFFERED"], "1")


if __name__ == "__main__":
    unittest.main()
