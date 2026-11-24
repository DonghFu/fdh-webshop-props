"""CPU tests for shard evidence and allocation guards; GPU stages run on server."""

import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from benchmark.webshop_model_probe import audit_files, check_outputs, finish_hybrid_process, idle_gpu_check, main, shard_header, shutdown_engine


class ModelProbeTest(unittest.TestCase):
    def test_isolated_exit_preserves_quality_failure_and_cleanup_order(self):
        for passed in (True, False):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as tmp:
                events = []
                torch = Mock()
                torch.tensor.return_value.item.return_value = int(passed)
                torch.cuda.synchronize.side_effect = lambda: events.append("sync")
                torch.distributed.all_reduce.side_effect = lambda *a, **k: events.append("quality_reduce")
                torch.distributed.barrier.side_effect = lambda: events.append("barrier")
                shutdown = Mock(side_effect=lambda: events.append("shutdown"))
                llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(shutdown=shutdown)))
                cleanup = Mock(side_effect=lambda **kw: events.append("cleanup"))
                def exit_child(code):
                    events.append("exit")
                    raise SystemExit(code)
                args = SimpleNamespace(output=Path(tmp), model=Path(tmp))
                # A remote rank failing must also make a locally passing rank exit 1.
                result = {"rank": 0, "quality": {"passed": True}}
                with patch.dict("os.environ", {"RANK": "0", "LOCAL_RANK": "0"}), \
                     patch("benchmark.webshop_model_probe.os._exit", side_effect=exit_child):
                    with self.assertRaises(SystemExit) as stopped:
                        finish_hybrid_process(args, result, torch, llm, cleanup)
                self.assertEqual(stopped.exception.code, 0 if passed else 1)
                self.assertEqual(events, ["sync", "quality_reduce", "barrier", "shutdown", "cleanup", "exit"])
                cleanup.assert_called_once_with(shutdown_ray=False)
                record = json.loads((Path(tmp)/"hybrid_exit_rank0.json").read_text())
                self.assertTrue(record["cleanup_completed"])
                self.assertEqual(record["all_rank_quality_passed"], passed)
                self.assertEqual(record["exit_code"], stopped.exception.code)

    def test_cleanup_error_cannot_be_overridden_by_isolated_exit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"RANK": "0", "LOCAL_RANK": "0"}), \
             patch("benchmark.webshop_model_probe.os._exit") as exit_child:
            torch = Mock()
            torch.tensor.return_value.item.return_value = 1
            llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(shutdown=Mock())))
            args = SimpleNamespace(output=Path(tmp), model=Path(tmp))
            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                finish_hybrid_process(args, {"rank": 0, "quality": {"passed": True}}, torch, llm,
                                      Mock(side_effect=RuntimeError("cleanup failed")))
            exit_child.assert_not_called()
            self.assertFalse((Path(tmp)/"hybrid_exit_rank0.json").exists())

    def test_isolated_exit_requires_an_owned_torchrun_child(self):
        with patch.dict("os.environ", {}, clear=True), patch("benchmark.webshop_model_probe.os._exit") as exit_child:
            with self.assertRaisesRegex(RuntimeError, "torchrun child"):
                finish_hybrid_process(None, None, None, None, None)
            exit_child.assert_not_called()

    def test_suite_failure_exits_with_preserved_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", ["probe", "--stage", "verify-fix", "--config", "resolved.yaml", "--output", tmp]), \
                patch("benchmark.webshop_model_probe.suite", return_value={"all_stages_succeeded": False, "stages": []}):
            with self.assertRaisesRegex(RuntimeError, "output-quality"):
                main()
            self.assertFalse(json.loads((Path(tmp)/"verify-fix.json").read_text())["all_stages_succeeded"])
            self.assertEqual(json.loads((Path(tmp)/"verify-fix_failed.json").read_text())["error_type"], "RuntimeError")

    def test_completion_is_not_correct_generation(self):
        healthy = [{"name": "capital", "output": "Paris"}, {"name": "arithmetic", "output": "4"},
                   {"name": "webshop", "output": "<action>search[red cotton t-shirt]</action>"}]
        self.assertTrue(check_outputs(healthy)["passed"])
        for sample in healthy:
            broken = [{**item, "output": "Line Line"} if item is sample else item for item in healthy]
            self.assertFalse(check_outputs(broken)["passed"])
        self.assertFalse(check_outputs([])["passed"])

    def test_engine_is_shutdown_before_distributed_cleanup(self):
        from unittest.mock import Mock
        shutdown = Mock()
        shutdown_engine(SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(shutdown=shutdown))))
        shutdown.assert_called_once()

    def test_official_identity_mismatch_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "model.safetensors"
            header = json.dumps({"lm_head.weight": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]}}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"1234")
            item = {"name": path.name, "size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            manifest = {"repo": "test", "revision": "test", "source": "test", "files": [item]}
            report = audit_files(root, manifest)
            self.assertTrue(report["all_official_shards_match"])
            self.assertEqual(report["key_tensors"]["lm_head.weight"]["shape"], [1, 2])
            path.write_bytes(path.read_bytes()[:-1] + b"5")
            report = audit_files(root, manifest)
            self.assertEqual(report["shards"][0]["status"], "different")
            self.assertFalse(report["all_official_shards_match"])
            path.unlink()
            self.assertEqual(audit_files(root, manifest)["shards"][0]["status"], "missing")

    def test_truncated_headers_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            for content in (b"short", struct.pack("<Q", 20000000)):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    shard_header(path)

    def test_occupied_gpus_fail_before_model_loading(self):
        with patch("benchmark.webshop_model_probe.subprocess.run", return_value=SimpleNamespace(stdout="0, 47000\n1, 49000\n")):
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                idle_gpu_check("0,1")
        with patch("benchmark.webshop_model_probe.subprocess.run", return_value=SimpleNamespace(stdout="0, 0\n1, 10\n")):
            self.assertEqual(len(idle_gpu_check("0,1")), 2)
        with self.assertRaises(ValueError):
            idle_gpu_check("0,0")


if __name__ == "__main__":
    unittest.main()
