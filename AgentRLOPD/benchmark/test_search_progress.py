"""Progress reporting must distinguish validation from actual training updates."""

from contextlib import redirect_stdout
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from analysis.search_progress import inspect_run

def load_utility(name):
    # Load these stdlib utilities without importing verl's GPU protocol package.
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", Path(__file__).resolve().parents[1] / f"verl/utils/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

progress_module = load_utility("progress")
ProgressPrinter = progress_module.ProgressPrinter
Tracking = load_utility("tracking").Tracking


class SearchProgressTest(unittest.TestCase):
    def test_initial_validation_is_not_an_update_and_lines_are_newline_delimited(self):
        out = io.StringIO()
        with redirect_stdout(out):
            printer = ProgressPrinter({"total_training_steps": 150, "experiment_name": "grpo", "val_before_train": True})
            printer.log({"val/nq/test_score": .3}, 0)
            printer.log({"val/nq/test_score": .4}, 10)
            printer.log({"training/global_step": 1}, 1)
            printer.log({"training/global_step": 1}, 1)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("initial validation pending", lines[0])
        self.assertIn("initial validation completed", lines[1])
        self.assertIn("1/150: update completed", lines[2])
        self.assertNotIn("\r", out.getvalue())

    def test_tracking_progress_is_opt_in_and_shared_by_algorithm_loggers(self):
        out = io.StringIO()
        with redirect_stdout(out):
            tracker = Tracking("search", "grpo", default_backend=[], config={"trainer": {"total_training_steps": 150}})
            tracker.log({"training/global_step": 1}, 1)
        self.assertEqual(out.getvalue(), "")
        with redirect_stdout(out), patch.dict(sys.modules, {"verl": ModuleType("verl"), "verl.utils": ModuleType("verl.utils"), "verl.utils.progress": progress_module}):
            tracker = Tracking("search", "grpo", default_backend=[], config={"trainer": {"total_training_steps": 150, "log_progress": True}})
            tracker.log({"training/global_step": 2}, 2)
        self.assertIn("2/150: update completed", out.getvalue())

    def test_live_log_reader_distinguishes_initial_validation_and_completed_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"launch.json").write_text(json.dumps({"steps": 150, "model": "4b", "method": "grpo"}))
            log = folder/"train.log"
            log.write_text("test_gen_batch meta info: {'validate': True}\nvalidation generation end\n")
            report = inspect_run(folder)
            self.assertIsNone(report["completed_updates_observed"])
            self.assertIn("初始验证阶段", report["status_hint"])
            log.write_text("Initial validation metrics: ...\nstep:0 - val/nq/test_score:0.3\n")
            self.assertIsNone(inspect_run(folder)["completed_updates_observed"])
            self.assertIn("初始验证已完成", inspect_run(folder)["status_hint"])
            log.write_text("\x1b[36m(TaskRunner)\x1b[0m step:3 - training/global_step:3.000 - actor/grad_norm:0.1\n")
            self.assertEqual(inspect_run(folder)["completed_updates_observed"], 3)
            (folder/"failed.json").write_text("{}")
            self.assertIn("失败", inspect_run(folder)["status_hint"])

    def test_speed_summary_separates_workload_and_excludes_first_step_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"launch.json").write_text(json.dumps({"steps": 150, "model": "4b", "method": "grpo"}))
            (folder/"train.log").write_text(
                "step:0 - val/nq/tool_call_count/mean:0.674\n"
                "step:1 - training/global_step:1.000 - timing_s/gen:300.000 - global_seqlen/mean:293518.000\n"
                "step:2 - training/global_step:2.000 - timing_s/gen:100.000 - timing_s/update_actor:20.000\n"
                "step:3 - training/global_step:3.000 - timing_s/gen:120.000 - timing_s/update_actor:24.000\n")
            report = inspect_run(folder)
            self.assertEqual(report["recent_training_metrics"][0]["global_seqlen/mean"], 293518)
            self.assertEqual(report["initial_validation_metrics_observed"]["val/nq/tool_call_count/mean"], .674)
            self.assertEqual(report["median_sample_steps"], [2, 3])
            self.assertEqual(report["timing_medians_excluding_step1"]["timing_s/gen"], 110)
            self.assertEqual(report["timing_medians_excluding_step1"]["timing_s/update_actor"], 22)


if __name__ == "__main__":
    unittest.main()
