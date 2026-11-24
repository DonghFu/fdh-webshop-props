import tempfile
import unittest
from pathlib import Path

from benchmark.resume_step_opsd import HYDRA_PREFIX, build_resume_command


class ResumeStepOPSDTest(unittest.TestCase):
    def test_reuses_original_overrides_and_complete_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="stepopsd_8b_") as temporary:
            run_dir = Path(temporary) / "stepopsd_8b_s0_full"
            actor_dir = run_dir / "global_step_10" / "actor"
            actor_dir.mkdir(parents=True)
            (run_dir / "latest_checkpointed_iteration.txt").write_text("10")
            (run_dir / "global_step_10" / "data.pt").write_bytes(b"data")
            for kind in ("model", "optim", "extra_state"):
                for rank in range(2):
                    (actor_dir / f"{kind}_world_size_2_rank_{rank}.pt").write_bytes(b"shard")
            original = [f'trainer.default_local_dir="{run_dir}"',
                        'trainer.resume_mode="disable"',
                        "trainer.total_training_steps=150",
                        "trainer.n_gpus_per_node=2", "trainer.nnodes=1",
                        "+algorithm.step_opsd.stale_refresh_steps=10"]
            (run_dir / "train.log").write_text(HYDRA_PREFIX + repr(original) + "\n")

            command, step = build_resume_command(run_dir)
            self.assertEqual(step, 10)
            self.assertEqual(command[3:-1], [arg for arg in original if not arg.startswith("trainer.resume_mode=")])
            self.assertEqual(command[-1], "trainer.resume_mode=auto")

            (actor_dir / "model_world_size_2_rank_1.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                build_resume_command(run_dir)
