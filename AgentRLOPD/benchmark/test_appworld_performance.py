"""Stdlib tests for bounded, non-invasive AppWorld performance collection."""

import json
from pathlib import Path
import tempfile
import unittest

from analysis.collect_appworld_performance import (
    cgroup_paths,
    collect_runs,
    log_tail,
    parse_metrics,
    quota_cores,
    timing_summary,
)


class PerformanceTests(unittest.TestCase):
    def test_realistic_scalar_lines_only(self):
        text = (
            "[response] secret example timing_s/step:99\n"
            "\x1b[36m(TaskRunner pid=5)\x1b[0m step:5 - timing_s/gen:600.1 - "
            "timing_s/step:1000 - timing_s/testing:300 - episode/length/mean:21.1\n"
            "step:6 - timing_s/gen:500 - timing_s/step:700 - actor/loss:0.01\n"
        )
        rows = parse_metrics(text)
        self.assertEqual([r["step"] for r in rows], [5, 6])
        self.assertNotIn("actor/loss", rows[-1])
        summary = timing_summary(rows)
        self.assertEqual(summary["without_validation_or_save"]["n"], 1)
        self.assertEqual(summary["all"]["median_seconds"]["timing_s/gen"], 550.05)

    def test_bounded_tail_discards_partial_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            original = (
                b"x" * 100 + b"\nstep:1 - timing_s/step:12\nstep:2 - timing_s/step:99"
            )
            path.write_bytes(original)
            text, evidence = log_tail(path, 80)
            self.assertEqual(parse_metrics(text), [{"step": 1, "timing_s/step": 12.0}])
            self.assertEqual(evidence["tail_bytes"], 80)
            self.assertEqual(path.read_bytes(), original)

    def test_quota_and_namespace_hierarchy(self):
        self.assertEqual(quota_cores("800000 100000"), 8)
        self.assertIsNone(quota_cores("max 100000"))
        self.assertIsNone(quota_cores("-1 100000"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "proc/self").mkdir(parents=True)
            (root / "proc/self/cgroup").write_text("0::/job/worker\n")
            (root / "cg/job/worker").mkdir(parents=True)
            (root / "cg/job/cpu.max").write_text("800000 100000")
            result = cgroup_paths(root / "proc", root / "cg")
            self.assertEqual(result[str(root / "cg/job/cpu.max")], "800000 100000")

    def test_collection_leaves_source_unchanged_and_excludes_task_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "checkpoints/appworld_4b_full_20261021/grpo"
            run.mkdir(parents=True)
            (run / "launch.json").write_text(
                json.dumps(
                    {
                        "command": [
                            "python",
                            "-m",
                            "trainer",
                            "data.train_batch_size=16",
                            'env.appworld.root="/private/path"',
                        ]
                    }
                )
            )
            log = run / "train.log"
            log.write_text("[response] task secret\nstep:1 - timing_s/step:12\n")
            before = {p.name: p.read_bytes() for p in run.iterdir()}
            records = collect_runs(root)
            self.assertEqual(records[0]["config"], {"data.train_batch_size": 16})
            self.assertNotIn("task secret", json.dumps(records))
            self.assertEqual(before, {p.name: p.read_bytes() for p in run.iterdir()})


if __name__ == "__main__":
    unittest.main()
