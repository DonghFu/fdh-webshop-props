"""Resume only validated published training state, preserving the original recipe."""

import tempfile
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

from benchmark.scienceworld_matrix import command, resolve, pending_runs, stream_training, main


class ScienceWorldResumeTest(unittest.TestCase):
    def fixture(self, root):
        (root / "scienceworld_preflight.json").write_text("{}")
        run = root / "stepopsd"
        run.mkdir()
        cmd = command("8b", "stepopsd", run, "/tmp/data", steps=150)
        cfg = resolve(cmd)
        OmegaConf.save(cfg, run / "resolved.yaml", resolve=True)
        (run / "launch.json").write_text(json.dumps({"method": "stepopsd", "command": cmd}))
        (run / "failed.json").write_text('{"error":"alignment"}')
        (run / "latest_checkpointed_iteration.txt").write_text("110")
        ckpt = run / "global_step_110"
        (ckpt / "actor").mkdir(parents=True)
        (ckpt / "data.pt").write_bytes(b"dataloader")
        for kind in ("model", "optim", "extra_state"):
            for rank in range(8):
                (ckpt / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"shard")
        return run, cmd, cfg

    def test_resume_110_keeps_every_original_training_option_and_does_not_mutate_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, cmd, cfg = self.fixture(root)
            before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            new_cmd, resumed = pending_runs(root, [("stepopsd", cmd)], [cfg], True, True)[0][1:]
            self.assertEqual(resumed.trainer.resume_from_path, str(run / "global_step_110"))
            self.assertEqual(resumed.trainer.total_training_steps, 150)
            self.assertEqual(new_cmd[-2], "trainer.resume_mode=resume_path")
            self.assertEqual(new_cmd[:-2], [arg for arg in cmd if not arg.startswith("trainer.resume_mode=")])
            self.assertEqual(before, {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()})

    def test_rejects_missing_shard_changed_recipe_and_no_explicit_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, cmd, cfg = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "requires --append"):
                pending_runs(root, [("stepopsd", cmd)], [cfg], resume=True)
            changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            changed.env.seed = 42
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                pending_runs(root, [("stepopsd", cmd)], [changed], True, True)
            (run / "failed.json").unlink()
            with self.assertRaisesRegex(ValueError, "may still be active"):
                pending_runs(root, [("stepopsd", cmd)], [cfg], True, True)
            (run / "failed.json").write_text("{}")
            shard = run / "global_step_110/actor/optim_world_size_8_rank_7.pt"
            shard.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Incomplete"):
                pending_runs(root, [("stepopsd", cmd)], [cfg], True, True)

    def test_log_append_preserves_traceback(self):
        class Lines(list):
            def close(self): pass
        class Process:
            stdout = Lines(["resumed step 111\n"])
            def wait(self): return 0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train.log").write_text("original traceback\n")
            with patch("benchmark.scienceworld_matrix.subprocess.Popen", return_value=Process()):
                stream_training(["python", "-m", "trainer"], root, append_log=True)
            text = (root / "train.log").read_text()
            self.assertTrue(text.startswith("original traceback\n"))
            self.assertIn("RESUME attempt", text)
            self.assertIn("resumed step 111", text)

    def test_main_archives_previous_failure_and_keeps_original_recipe_on_success_or_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                models = root / "models"
                model = models / "Qwen3-8B"
                model.mkdir(parents=True)
                (model / "config.json").write_text('{"model_type":"qwen3"}')
                output = root / "output"
                output.mkdir()
                with patch.dict(os.environ, {"MODELS_ROOT": str(models)}):
                    run, cmd, cfg = self.fixture(output)
                    (run / "train.log").write_text("old failure\n")
                    original = {name: (run / name).read_bytes() for name in ("resolved.yaml", "launch.json")}
                    def train(cmd, dest, append_log=False):
                        self.assertTrue(append_log)
                        self.assertIn("trainer.resume_mode=resume_path", cmd)
                        if fail:
                            raise RuntimeError("test trainer failure")
                        (dest / "latest_checkpointed_iteration.txt").write_text("150")
                    gpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 8,
                        get_device_name=lambda i: "NVIDIA H100"))
                    argv = ["scienceworld_matrix", "--model", "8b", "--methods", "stepopsd",
                        "--steps", "150", "--data-root", "/tmp/data", "--output-root", str(output), "--append", "--resume"]
                    with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"torch": gpu}), \
                            patch("benchmark.scienceworld_data.prepare"), \
                            patch("benchmark.scienceworld_probe.probe", return_value={}), \
                            patch("benchmark.search_matrix.check_idle_allocation"), \
                            patch("benchmark.scienceworld_matrix.stream_training", side_effect=train):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "test trainer failure"):
                                main()
                        else:
                            main()
                    self.assertEqual(original, {name: (run / name).read_bytes() for name in original})
                    self.assertEqual((run / "train.log").read_text(), "old failure\n")
                    attempts = list((run / "resume_attempts").iterdir())
                    self.assertEqual(len(attempts), 1)
                    self.assertEqual(json.loads((attempts[0] / "previous_failed.json").read_text()), {"error": "alignment"})
                    self.assertEqual((run / "completed.json").exists(), not fail)
                    self.assertEqual((run / "failed.json").exists(), fail)


if __name__ == "__main__":
    unittest.main()
