"""Suite orchestration and checkpoint/metric acceptance; no GPU model mocks as results."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark import appworld_smoke_suite as suite


def complete_fixture(run, size, method):
    run = Path(run)
    actor = run / "global_step_1/actor"
    actor.mkdir(parents=True)
    (run / "global_step_1/data.pt").write_bytes(b"fixture")
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (actor / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"fixture")
    (run / "launch.json").write_text(
        json.dumps(
            dict(
                method=method,
                stage="smoke",
                model="/models/" + suite.MODELS[size],
                command=["python", "-m", "trainer", 'algorithm.adv_estimator="gigpo"'],
            )
        )
    )
    (run / "completed.json").write_text(json.dumps(dict(method=method, mode="train")))
    (run / "preflight.json").write_text(
        json.dumps(dict(placeholder_argument_log_and_next_step=True))
    )
    (run / "latest_checkpointed_iteration.txt").write_text("1")
    (run / "train.log").write_text(
        "step:1 - timing_s/step:10 - timing_s/update_actor:2 - "
        "actor/pg_loss:0.001 - val/appworld/tgc:0.0 - val/appworld/episode_count:8 - "
        + suite.METHOD_METRIC[method]
        + ":0.001\n"
    )


class AppWorldSmokeSuiteTest(unittest.TestCase):
    def test_first_failure_does_not_skip_remaining_twenty_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []

            def runner(command, log):
                size = command[command.index("--model") + 1]
                method = command[command.index("--methods") + 1]
                run = Path(command[command.index("--output-root") + 1]) / method
                calls.append((size, method))
                if len(calls) == 1:
                    return 7
                complete_fixture(run, size, method)
                return 0

            with patch.object(suite, "ROOT", root):
                result = suite.run_suite(
                    list(suite.MODELS),
                    list(suite.METHODS),
                    root / "summary",
                    runner=runner,
                )
            self.assertEqual(len(calls), 21)
            self.assertEqual((result["passed"], result["failed"]), (20, 1))
            self.assertEqual(result["cases"][-1]["status"], "passed")
            self.assertEqual(
                json.loads((root / "summary/summary.json").read_text())["status"],
                "failed",
            )
            self.assertEqual(
                len((root / "summary/summary.tsv").read_text().splitlines()), 22
            )

    def test_zero_exit_cannot_hide_missing_optimizer_nonfinite_loss_or_incomplete_eval(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            complete_fixture(run, "4b", "sdar")
            errors, _ = suite.verify_case(run, "4b", "sdar")
            self.assertEqual(errors, [])  # Zero TGC is allowed for a one-step smoke.
            (run / "global_step_1/actor/optim_world_size_8_rank_7.pt").unlink()
            text = (
                (run / "train.log")
                .read_text()
                .replace("actor/pg_loss:0.001", "actor/pg_loss:nan")
                .replace("episode_count:8", "episode_count:7")
            )
            (run / "train.log").write_text(text)
            errors, metrics = suite.verify_case(run, "4b", "sdar")
            self.assertTrue(any("optim_world_size" in error for error in errors))
            self.assertTrue(any("actor/pg_loss" in error for error in errors))
            self.assertTrue(any("8 tasks" in error for error in errors))
            self.assertEqual(metrics["actor/pg_loss"], "nan")

    def test_ctrl_c_stops_suite_and_preserves_remaining_pending_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def interrupt(command, log):
                raise KeyboardInterrupt

            with patch.object(suite, "ROOT", root):
                result = suite.run_suite(
                    ["1p7b"], ["grpo", "sdar"], root / "summary", runner=interrupt
                )
            self.assertEqual(result["status"], "interrupted")
            self.assertEqual(
                [c["status"] for c in result["cases"]], ["interrupted", "pending"]
            )


if __name__ == "__main__":
    unittest.main()
