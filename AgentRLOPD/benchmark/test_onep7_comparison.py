import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_system.group_success import group_success_priors
from benchmark import onep7_comparison as launch


class Onep7Tests(unittest.TestCase):
    def test_fourteen_actual_hydra_configs_and_method_identity(self):
        for task in ("alfworld", "search"):
            for method in launch.METHODS:
                with self.subTest(task=task, method=method):
                    command = launch.build_command(task, method, Path("/tmp/run"), seed=3)
                    cfg = launch.resolve(command)
                    self.assertTrue(cfg.actor_rollout_ref.model.path.endswith("/Qwen3-1.7B"))
                    self.assertEqual(cfg.trainer.n_gpus_per_node, 8 if task == "alfworld" else 4)
                    self.assertEqual(cfg.trainer.total_training_steps, 150)
                    self.assertEqual(cfg.trainer.resume_mode, "disable")
                    self.assertEqual(bool(cfg.trainer.get("report_episode_metrics", False)), task == "alfworld")
                    self.assertTrue(cfg.trainer.log_progress)
                    self.assertEqual(cfg.env.seed, 3)
                    self.assertEqual(len(command[4:]), len({s.split("=", 1)[0].lstrip("+") for s in command[4:]}))
                    if task == "alfworld":
                        self.assertTrue(cfg.env.alfworld.fixed_eval)
                        self.assertEqual(cfg.env.alfworld.eval_panel_seed, 1000)
                        self.assertEqual(cfg.data.val_batch_size, 128)
                        self.assertFalse(cfg.actor_rollout_ref.rollout.val_kwargs.do_sample)
                        self.assertEqual(cfg.env.max_steps, 50)
                    else:
                        self.assertEqual(cfg.env.search.max_workers, 8)
                        self.assertEqual(cfg.trainer.test_freq, 150)
                        self.assertEqual(cfg.data.val_batch_size, 512)
                        self.assertEqual(cfg.data.train_batch_size, 256 if method == "gigpo" else 128)
                        self.assertEqual(cfg.env.rollout.n, 5 if method == "gigpo" else 8)
                    if method == "gigpo":
                        self.assertEqual(cfg.algorithm.adv_estimator, "gigpo")
                    if method == "sdar":
                        self.assertEqual(cfg.algorithm.sdar.sdar_coef, .01)
                        self.assertEqual(cfg.algorithm.sdar.gate_beta, 5.)
                    if method == "stepopsd":
                        self.assertEqual(cfg.trainer.save_freq, cfg.algorithm.step_opsd.stale_refresh_steps)
                    if method == "agentopsd":
                        self.assertEqual(cfg.algorithm.opsd.get("group_prior_source", "reward"),
                                         "episode_success" if task == "alfworld" else "reward")
                    if method == "esopd":
                        self.assertTrue(command[3].endswith("main_es_opd"))
                        self.assertEqual(cfg.algorithm.es_opd.coef, .001)
                        self.assertEqual(cfg.algorithm.es_opd.routing, "quadrant")
                        self.assertEqual(cfg.algorithm.es_opd.divergence, "fkl")
                        self.assertTrue(cfg.algorithm.es_opd.reuse_distribution_forward)

    def test_outcome_prior_deduplicates_turns_and_padding_not_reward_ten(self):
        # One success among eight trajectories must be 1/8, even with extra
        # successful turns and padded copies of the same trajectory.
        uid = ["q"] * 11
        traj = list(range(8)) + [0, 0, 1]
        success = [1] + [0] * 7 + [1, 1, 0]
        self.assertEqual(group_success_priors(uid, traj, success), [.125] * 11)
        with self.assertRaises(ValueError):
            group_success_priors(["q"], [0], [10])
        with self.assertRaises(ValueError):
            group_success_priors(["q", "q"], [0, 0], [1, 0])
        self.assertEqual(group_success_priors(["q", "r"], [0, 1], [0, 1]), [.0001, .9999])

    def test_nonempty_output_is_rejected_before_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "grpo_alfworld_1p7b_s0_full"
            folder.mkdir()
            (folder / "train.log").write_text("keep")
            args = SimpleNamespace(task="alfworld", methods=["grpo"], output_root=Path(tmp),
                                   steps=150, seed=0, dry_run=False)
            with patch.object(launch, "preflight") as check:
                with self.assertRaises(FileExistsError):
                    launch.run(args)
                check.assert_not_called()
            self.assertEqual((folder / "train.log").read_text(), "keep")

    def test_dry_run_neither_creates_outputs_nor_loads_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "absent"
            args = SimpleNamespace(task="search", methods=["grpo", "esopd"], output_root=target,
                                   steps=150, seed=0, dry_run=True)
            with patch.object(launch, "preflight") as check, patch("builtins.print"):
                launch.run(args)
                check.assert_not_called()
            self.assertFalse(target.exists())

    def test_search_reuses_owned_four_gpu_retriever_and_stops_on_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(task="search", methods=["grpo", "esopd"], output_root=Path(tmp),
                                       steps=150, seed=0, dry_run=False)
                retriever = Mock()
                retriever.poll.return_value = None
                matrix = launch.search_matrix
                with patch.object(matrix, "preflight"), patch.object(matrix, "check_idle_allocation"), \
                     patch.object(matrix, "dataset_profile", return_value={}), \
                     patch.object(matrix.subprocess, "Popen", return_value=retriever) as start, \
                     patch.object(matrix, "wait_for_retriever", return_value="http://127.0.0.1:8123/retrieve"), \
                     patch.object(matrix, "stream_training", side_effect=RuntimeError("failed") if fail else None) as train:
                    if fail:
                        with self.assertRaises(RuntimeError):
                            launch.run(args)
                        self.assertEqual(train.call_count, 1)
                        self.assertFalse((Path(tmp) / "esopd_search_1p7b_s0_full_paper").exists())
                        self.assertTrue((Path(tmp) / "grpo_search_1p7b_s0_full_paper/failed.json").exists())
                    else:
                        launch.run(args)
                        self.assertEqual(train.call_count, 2)
                        folder = Path(tmp) / "esopd_search_1p7b_s0_full_paper"
                        self.assertTrue((folder / "completed.json").exists())
                        self.assertTrue((folder / "es_opd_resolved.yaml").exists())
                        meta = json.loads((folder / "launch.json").read_text())
                        self.assertEqual(meta["recipe"], "paper_search_20261013")
                        self.assertEqual(meta["esopd_preset"], "fkl_route_v2")
                    start.assert_called_once()
                    self.assertIn("--faiss_gpu", start.call_args.args[0])
                    self.assertEqual(start.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "4,5,6,7")
                    retriever.terminate.assert_called_once()

    def test_stream_training_gpu_visibility_and_owned_interrupt_cleanup(self):
        for task in ("alfworld", "search"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                child = Mock()
                child.stdout.__iter__ = Mock(side_effect=KeyboardInterrupt)
                with patch.object(launch.subprocess, "Popen", return_value=child) as start:
                    with self.assertRaises(KeyboardInterrupt):
                        launch.stream_training(["python", "train"], Path(tmp), task)
                    self.assertEqual(start.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],
                                     "0,1,2,3,4,5,6,7" if task == "alfworld" else "0,1,2,3")
                    child.terminate.assert_called_once()
                    child.wait.assert_called_once_with(timeout=30)
                    child.stdout.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
