"""Traceback collection must also work when startup failed before preparation."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from benchmark.webshop_esopd_failure_audit import collect


class WebShopESOPDFailureAuditTest(unittest.TestCase):
    def test_captures_outer_preparation_error_without_any_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "analysis").mkdir()
            launch = root / "analysis/webshop_ref_1p7b_esopd_stamp_launch.txt"
            launch.write_text("Traceback\nValueError: invalid index\n")
            before = launch.read_bytes(), launch.stat().st_mtime_ns
            result = collect(root, root / "returned")
            self.assertFalse(result["runs"])
            self.assertEqual(result["launch_logs"], [str(launch.resolve())])
            self.assertEqual(before, (launch.read_bytes(), launch.stat().st_mtime_ns))
            for entry in result["files"]:
                payload = gzip.decompress((root / "returned" / entry["returned"]).read_bytes())
                self.assertEqual(payload, launch.read_bytes())
                self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["copied_sha256"])
            self.assertFalse(result["read_model_weights"])

    def test_tail_offsets_weights_exclusion_and_three_model_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            originals = {}
            for size in ("1p7b", "4b", "8b"):
                cohort = root / "checkpoints" / f"webshop_ref_{size}_esopd_stamp"
                run = cohort / "esopd"
                (run / "checkpoints/global_step_150/actor").mkdir(parents=True)
                (run / "checkpoints/global_step_150/actor/model.pt").write_bytes(b"DO NOT COPY WEIGHTS")
                (run / "train.log").write_bytes(b"x" * (4 * 1024**2 + 100) + b"\nERROR final traceback\n")
                (run / "exit.json").write_text('{"exit_code":1}')
                originals.update({str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()})
            result = collect(root, root / "returned")
            self.assertEqual({r["model"] for r in result["runs"]}, {"1p7b", "4b", "8b"})
            self.assertFalse(any(entry["source"].endswith(".pt") for entry in result["files"]))
            for entry in result["files"]:
                payload = gzip.decompress((root / "returned" / entry["returned"]).read_bytes())
                original = Path(entry["source"]).read_bytes()
                self.assertEqual(payload, original[entry["offset"]:entry["offset"] + entry["copied_bytes"]])
                if entry["returned"].endswith("train.log.tail.gz"):
                    self.assertGreater(entry["offset"], 0)
                    self.assertIn(b"ERROR final traceback", payload)
            self.assertTrue(all(before == (Path(path).read_bytes(), Path(path).stat().st_mtime_ns)
                                for path, before in originals.items()))

    def test_limits_symlinks_and_existing_output_are_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "analysis").mkdir(parents=True)
            external = Path(tmp) / "outside.txt"
            external.write_text("not collected")
            (root / "analysis/webshop_ref_8b_esopd_external_launch.txt").symlink_to(external)
            for index in range(4):
                path = root / f"analysis/webshop_ref_1p7b_esopd_{index}_launch.txt"
                path.write_text("startup failure " * 100)
            result = collect(root, root / "returned", max_launches=2, total_limit=2000)
            self.assertEqual(len(result["launch_logs"]), 2)
            self.assertLessEqual(result["raw_bytes"], 2000)
            self.assertTrue(result["skipped"])
            self.assertFalse(any("external" in row["source"] for row in result["files"]))
            with self.assertRaises(FileExistsError):
                collect(root, root / "returned")
            saved = json.loads((root / "returned/manifest.json").read_text())
            self.assertEqual(saved["files"], result["files"])

    def test_no_evidence_is_reported_instead_of_exporting_only_source_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "No new WebShop"):
                collect(root, root / "returned")
            self.assertFalse((root / "returned").exists())


if __name__ == "__main__":
    unittest.main()
