"""Exercise real discovery/byte capture without models, simulators or GPUs."""
import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path

from benchmark.scienceworld_failure_audit import collect


class FailureAuditTests(unittest.TestCase):
    def test_all_8b_layouts_and_failure_before_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            paths = [root / "checkpoints/scienceworld_grpo150_stamp/8b/rlsd",
                     root / "checkpoints/scienceworld_8b_full_stamp/stepopsd",
                     root / "checkpoints/scienceworld_grpo150_stamp/8b/sdar"]
            for run in paths:
                run.mkdir(parents=True)
                (run / "launch.json").write_text('{"method":"' + run.name + '"}')
            (paths[0] / "train.log").write_bytes(b"startup\nTraceback\nRuntimeError: sample\n")
            (paths[1] / "train.log").write_bytes(b"step:59\n")
            (paths[2] / "failed.json").write_text('{"error":"config failed"}')
            # Other scales, unrelated tasks and symlinked runs must be excluded.
            wrong = root / "checkpoints/scienceworld_grpo150_stamp/4b/grpo"
            wrong.mkdir(parents=True)
            (wrong / "train.log").write_text("DO NOT COPY")
            (paths[2].parent / "agentopsd").symlink_to(paths[0], target_is_directory=True)
            weights = paths[0] / "model_world_size_8_rank_0.pt"
            weights.write_bytes(b"DO NOT READ")
            result = collect(root, root / "returned")
            self.assertEqual({r["path"] for r in result["runs"]}, {str(p) for p in paths})
            self.assertTrue(result["runs"][0]["failed"])
            self.assertFalse(result["errors"])
            self.assertTrue(all(".pt" not in f["source"] and "/4b/" not in f["source"] for f in result["files"]))
            for record in result["files"]:
                body = gzip.decompress((root / "returned" / record["returned"]).read_bytes())
                self.assertEqual(hashlib.sha256(body).hexdigest(), record["copied_sha256"])
            self.assertEqual(weights.read_bytes(), b"DO NOT READ")

    def test_missing_mount_does_not_create_empty_return(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with self.assertRaises(FileNotFoundError):
                collect(root, root / "returned")
            self.assertFalse((root / "returned").exists())


if __name__ == "__main__":
    unittest.main()
