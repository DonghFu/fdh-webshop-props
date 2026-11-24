import tempfile
import unittest
from pathlib import Path

from benchmark.resume_alfworld import HYDRA_PREFIX, build_resume_command


class ResumeAlfworldTest(unittest.TestCase):
    def test_gigpo_uses_last_complete_checkpoint_and_original_options(self):
        with tempfile.TemporaryDirectory(prefix="gigpo_4b_") as temporary:
            run_dir = Path(temporary) / "gigpo_4b_s0_full"
            actor_dir = run_dir / "global_step_120" / "actor"
            actor_dir.mkdir(parents=True)
            (run_dir / "latest_checkpointed_iteration.txt").write_text("120")
            (run_dir / "global_step_120" / "data.pt").write_bytes(b"data")
            for kind in ("model", "optim", "extra_state"):
                for rank in range(2):
                    (actor_dir / f"{kind}_world_size_2_rank_{rank}.pt").write_bytes(b"shard")
            (run_dir / "global_step_130" / "actor").mkdir(parents=True)
            original = [f'trainer.default_local_dir="{run_dir}"',
                        'trainer.resume_mode="disable"',
                        'algorithm.adv_estimator="gigpo"',
                        "trainer.total_training_steps=150",
                        "trainer.n_gpus_per_node=2", "trainer.nnodes=1"]
            (run_dir / "train.log").write_text(HYDRA_PREFIX + repr(original) + "\n")

            command, step = build_resume_command(run_dir, "gigpo")
            self.assertEqual(step, 120)
            self.assertEqual(command[2], "verl.trainer.main_ppo")
            self.assertEqual(command[3:-1], [arg for arg in original if not arg.startswith("trainer.resume_mode=")])
            self.assertEqual(command[-1], "trainer.resume_mode=auto")

            serialized_command, _ = build_resume_command(run_dir, "gigpo", serial_checkpoint=True)
            self.assertEqual(serialized_command[-1], "+actor_rollout_ref.actor.checkpoint.serial_rank_saves=true")

            (actor_dir / "optim_world_size_2_rank_1.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                build_resume_command(run_dir, "gigpo")
