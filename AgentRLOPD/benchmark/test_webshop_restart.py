"""Verify destructive restart boundaries without touching server jobs or GPUs."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from benchmark.webshop_restart import cleanup_paths, is_8b_job, remove_old_artifacts, require_idle_gpus, stop_8b_jobs


def record(args, cwd="/repo", ppid=1, start="100", state="S"):
    return {"args": args, "cwd": cwd, "ppid": ppid, "start": start, "state": state}


class RestartTest(unittest.TestCase):
    def test_real_cleanup_removes_only_old_8b_and_unlinks_artifact_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            old = root/"checkpoints/webshop_1k_8b_20261011"
            protected = root/"checkpoints/webshop_1k_4b_20261011"
            old.mkdir(parents=True)
            protected.mkdir()
            (old/"weights.pt").write_text("old")
            (protected/"weights.pt").write_text("keep")
            (root/"analysis").mkdir()
            (root/"analysis/webshop_1k_8b_20261011_launch.txt").write_text("old log")
            external_model = Path(outside)/"weights.pt"
            external_model.write_text("keep")
            link = root/"checkpoints/webshop_1k_8b_link"
            link.symlink_to(outside, target_is_directory=True)
            remove_old_artifacts(root)
            self.assertFalse(old.exists())
            self.assertFalse(link.is_symlink())
            self.assertFalse((root/"analysis/webshop_1k_8b_20261011_launch.txt").exists())
            self.assertEqual((protected/"weights.pt").read_text(), "keep")
            self.assertEqual(external_model.read_text(), "keep")

    def test_deletion_scope_preserves_4b_models_and_mixed_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["checkpoints/webshop_1k_8b_20261011_093801",
                     "checkpoints/webshop_1k_8b_fixcheck_20261012_130000",
                     "checkpoints/webshop_1k_4b_20261011_093735",
                     "checkpoints/webshop_comparison_1k/grpo_webshop_8b_s0_full_script",
                     "checkpoints/webshop_comparison_1k/grpo_webshop_4b_s0_full_script",
                     "checkpoints/esopd_alfworld_8b", "models/Qwen3-8B",
                     "analysis/webshop_model_probe_8b_lmhead_fixed",
                     "analysis/webshop_model_probe_4b", "analysis/webshop_diagnostics.json",
                     "analysis/webshop_1k_8b_20261011_093801_launch.txt",
                     "analysis/webshop_1k_4b_20261011_093735_launch.txt"]
            for name in names:
                (root/name).mkdir(parents=True)
            deleted = {str(p.relative_to(root)) for p in cleanup_paths(root)}
            self.assertEqual(deleted, {names[i] for i in (0, 1, 3, 7, 10)})

    def test_symlink_parent_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            (root/"checkpoints").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                cleanup_paths(root)

    def test_identifies_only_repository_8b_launchers_and_trainers(self):
        root = Path("/repo")
        self.assertTrue(is_8b_job(record(["bash", "examples/webshop_comparison/run_8b.sh"]), root))
        self.assertTrue(is_8b_job(record(["python", "-m", "benchmark.webshop_matrix", "--model", "8b"]), root))
        self.assertTrue(is_8b_job(record(["python", "-m", "verl.trainer.main_ppo",
            "trainer.default_local_dir=/repo/checkpoints/webshop_comparison_1k/grpo_webshop_8b_s0_full_script"]), root))
        self.assertTrue(is_8b_job(record(["bash", "-lc", "cd /repo; bash examples/webshop_comparison/run_8b.sh"], cwd="/gemini/code"), root))
        self.assertFalse(is_8b_job(record(["python", "-m", "benchmark.webshop_matrix", "--model", "4b"]), root))
        self.assertFalse(is_8b_job(record(["python", "-m", "benchmark.webshop_matrix", "--model", "8b"], cwd="/other"), root))
        self.assertFalse(is_8b_job(record(["grep", "examples/webshop_comparison/run_8b.sh"]), root))

    def test_other_training_driver_blocks_all_stop_actions(self):
        procs = {1000: record(["python", "restart"], ppid=1),
                 23: record(["python", "-m", "benchmark.webshop_matrix", "--model", "8b"]),
                 24: record(["python", "-m", "verl.trainer.main_ppo", "model=Qwen3-4B"])}
        with patch("benchmark.webshop_restart.processes", return_value=procs), \
             patch("os.getpid", return_value=1000), patch("os.kill") as kill, \
             patch("benchmark.webshop_restart.subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "Other training"):
                stop_8b_jobs(Path("/repo"), True)
            kill.assert_not_called()
            run.assert_not_called()

    def test_own_ancestors_survive_and_old_launchers_and_children_stop(self):
        live = {1000: record(["python", "restart"], ppid=999),
                999: record(["bash", "examples/webshop_comparison/run_8b.sh"]),
                23: record(["python", "-m", "benchmark.webshop_matrix", "--model", "8b"]),
                24: record(["python", "child"], ppid=23)}
        killed = []
        def kill(pid, sig):
            killed.append(pid)
            live.pop(pid, None)
        with patch("benchmark.webshop_restart.processes", side_effect=lambda: dict(live)), \
             patch("os.getpid", return_value=1000), patch("os.kill", side_effect=kill), \
             patch("benchmark.webshop_restart.subprocess.run") as run:
            stop_8b_jobs(Path("/repo"), True)
            self.assertEqual(killed, [23, 24])
            self.assertIn(999, live)
            self.assertIn(1000, live)
            run.assert_not_called()

    def test_no_existing_jobs_does_not_import_or_launch_ray_cli(self):
        with patch("benchmark.webshop_restart.processes", return_value={}), \
             patch("os.kill") as kill, patch("benchmark.webshop_restart.subprocess.run") as run:
            stop_8b_jobs(Path("/repo"), True)
            kill.assert_not_called()
            run.assert_not_called()

    def test_repository_ray_roots_and_children_stop_but_other_ray_is_preserved(self):
        live = {1000: record(["python", "restart"]),
                30: record(["/env/lib/site-packages/ray/core/src/ray/raylet/raylet"]),
                31: record(["ray::WorkerDict"], ppid=30, cwd="/tmp/ray"),
                32: record(["/env/lib/site-packages/ray/core/src/ray/gcs/gcs_server"]),
                40: record(["/env/lib/site-packages/ray/core/src/ray/raylet/raylet"], cwd="/other"),
                41: record(["ray::other"], ppid=40, cwd="/other")}
        killed = []
        def kill(pid, sig):
            killed.append(pid)
            live.pop(pid, None)
        with patch("benchmark.webshop_restart.processes", side_effect=lambda: dict(live)), \
             patch("os.getpid", return_value=1000), patch("os.kill", side_effect=kill), \
             patch("benchmark.webshop_restart.subprocess.run") as run:
            stop_8b_jobs(Path("/repo"), True)
            self.assertEqual(killed, [30, 31, 32])
            self.assertIn(40, live)
            self.assertIn(41, live)
            run.assert_not_called()

    def test_occupied_gpu_check_fails_instead_of_killing_gpu_processes(self):
        with patch.dict("os.environ", {"WEBSHOP_GPU_DEVICES": "0,1,2,3,4,5,6,7"}), \
             patch("benchmark.webshop_restart.subprocess.run", return_value=SimpleNamespace(stdout="0, 50000\n")), \
             patch("benchmark.webshop_restart.time.monotonic", side_effect=[0, 31]), patch("os.kill") as kill:
            with self.assertRaisesRegex(RuntimeError, "still occupied"):
                require_idle_gpus()
            kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
