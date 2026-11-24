"""Sequential AppWorld smoke matrix; preserve failures and test remaining cases.

Each case is a fresh base-model run with initial/final evaluation, one update
and checkpoint validation. This runner never invokes Git or stops foreign jobs.
"""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from benchmark.scienceworld_matrix import METHODS, MODELS
from benchmark.scienceworld_io import write_json
from analysis.collect_appworld_performance import ANSI, log_tail

ROOT = Path(__file__).resolve().parents[1]
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)"
METRIC = re.compile(r"([A-Za-z_][\w./-]*):\s*(" + NUMBER + r")(?![\w.])", re.I)
METHOD_METRIC = {
    "grpo": "actor/pg_loss",
    "gigpo": "actor/pg_loss",
    "rlsd": "rlsd/lambda",
    "sdar": "sdar/loss",
    "stepopsd": "step_opsd/lambda",
    "agentopsd": "opsd/granularity",
    "esopd": "es_opd/enabled",
}


def verify_case(run, size, method):
    """A zero exit code alone is insufficient to claim a training smoke passed."""
    run = Path(run)
    errors, metrics = [], {}
    try:
        completed = json.loads((run / "completed.json").read_text())
        launch = json.loads((run / "launch.json").read_text())
        if completed.get("method") != method or completed.get("mode") != "train":
            errors.append("Completion marker method/mode mismatch")
        if (
            launch.get("method"),
            launch.get("stage"),
            Path(launch.get("model", "")).name,
        ) != (method, "smoke", MODELS[size]):
            errors.append("Launch identity mismatch")
        preflight = json.loads((run / "preflight.json").read_text())
        if preflight.get("placeholder_argument_log_and_next_step") is not True:
            errors.append("Ellipsis HTTP regression preflight did not pass")
        if method == "gigpo":
            overrides = dict(
                arg.split("=", 1) for arg in launch.get("command", [])[3:] if "=" in arg
            )
            if json.loads(overrides.get("algorithm.adv_estimator", '""')) != "gigpo":
                errors.append("GiGPO advantage estimator was not enabled")
        if (run / "failed.json").exists():
            errors.append("failed.json exists")
        if (run / "latest_checkpointed_iteration.txt").read_text().strip() != "1":
            errors.append("Completed checkpoint step is not 1")
        checkpoint = run / "global_step_1"
        required = [checkpoint / "data.pt"] + [
            checkpoint / "actor" / f"{kind}_world_size_8_rank_{rank}.pt"
            for kind in ("model", "optim", "extra_state")
            for rank in range(8)
        ]
        absent = [
            str(p.relative_to(run))
            for p in required
            if not p.is_file() or p.stat().st_size == 0
        ]
        if absent:
            errors.append("Missing/empty checkpoint files: " + ", ".join(absent))
        text, _ = log_tail(run / "train.log", 4 * 1024 * 1024)
        for line in ANSI.sub("", text).splitlines():
            if re.search(r"\bstep:\s*1\s+-", line) and "timing_s/step:" in line:
                metrics = {key: float(value) for key, value in METRIC.findall(line)}
        for key in (
            "actor/pg_loss",
            "timing_s/update_actor",
            "val/appworld/tgc",
            "val/appworld/episode_count",
            METHOD_METRIC[method],
        ):
            if key not in metrics or not math.isfinite(metrics[key]):
                errors.append(f"Missing/nonfinite update or method metric: {key}")
        if metrics.get("val/appworld/episode_count") != 8:
            errors.append("Final smoke evaluation did not cover all 8 tasks")
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"Evidence error: {type(exc).__name__}: {exc}")
    # Strict JSON: keep a nonfinite metric visible without writing invalid JSON.
    return errors, {k: v if math.isfinite(v) else str(v) for k, v in metrics.items()}


def wait_idle(seconds=30):
    """Allow a previous child to release CUDA; never kill existing workloads."""
    deadline = time.monotonic() + seconds
    while True:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                "0,1,2,3,4,5,6,7",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        rows = result.stdout.strip().splitlines()
        if len(rows) == 8 and all(int(row.split(",")[-1]) <= 1024 for row in rows):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "GPU allocation remains occupied; no jobs were stopped. "
                + result.stdout.strip()
            )
        time.sleep(min(2, max(0, deadline - time.monotonic())))


def launch_case(command, log):
    wait_idle()
    with log.open("w") as stream:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            return process.wait()
        except KeyboardInterrupt:
            # Forward Ctrl-C so the matrix's ServerPool context can clean up its
            # separately owned services. Never use ray stop/pkill here.
            try:
                os.killpg(process.pid, signal.SIGINT)
                remaining, _ = process.communicate(timeout=30)
                stream.write(remaining or "")
            except (ProcessLookupError, subprocess.TimeoutExpired):
                print(
                    "[suite] Interrupted; inspect owned processes before restarting",
                    flush=True,
                )
            raise
        finally:
            process.stdout.close()


def run_suite(models, methods, output, seed=0, runner=launch_case):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        seed=seed,
        purpose="execution smoke, not convergence evidence",
        cases=[],
        passed=0,
        failed=0,
    )
    paths = [
        "benchmark/appworld_matrix.py",
        "benchmark/appworld_smoke_suite.py",
        "benchmark/appworld_runtime_compat.py",
        "verl/trainer/ppo/step_opsd_spans.py",
    ]
    report["source_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in paths
        if (ROOT / name).is_file()
    }
    for size in models:
        cohort = ROOT / "checkpoints" / f"appworld_{size}_smoke_{output.name}"
        for method in methods:
            report["cases"].append(
                dict(
                    model=size,
                    method=method,
                    status="pending",
                    run=str(cohort / method),
                    launch_log=str(output / f"{size}_{method}_launch.txt"),
                    command=[
                        sys.executable,
                        "-u",
                        "-m",
                        "benchmark.appworld_matrix",
                        "--model",
                        size,
                        "--stage",
                        "smoke",
                        "--seed",
                        str(seed),
                        "--methods",
                        method,
                        "--output-root",
                        str(cohort),
                        "--append",
                        "--base-port",
                        "0",
                    ],
                )
            )
    summary = output / "summary.json"
    write_json(summary, report)
    try:
        for index, case in enumerate(report["cases"], 1):
            print(
                f"[suite] {index}/{len(report['cases'])} START {case['model']}/{case['method']}",
                flush=True,
            )
            case["status"] = "running"
            write_json(summary, report)
            started = time.monotonic()
            try:
                case["returncode"] = runner(case["command"], Path(case["launch_log"]))
                if case["returncode"] != 0:
                    case["errors"] = [
                        f"Launcher exited {case['returncode']}; see launch log"
                    ]
                else:
                    case["errors"], case["metrics"] = verify_case(
                        case["run"], case["model"], case["method"]
                    )
                case["status"] = "failed" if case["errors"] else "passed"
            except (
                OSError,
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as exc:
                case["status"] = "failed"
                case["errors"] = [f"{type(exc).__name__}: {exc}"]
            case["seconds"] = time.monotonic() - started
            report[case["status"]] += 1
            write_json(summary, report)
            print(
                f"[suite] {case['status'].upper()} {case['model']}/{case['method']}",
                flush=True,
            )
    except KeyboardInterrupt:
        case["status"] = "interrupted"
        report["status"] = "interrupted"
        write_json(summary, report)
        return report
    report["status"] = "failed" if report["failed"] else "passed"
    write_json(summary, report)
    lines = ["model\tmethod\tstatus\tseconds\trun"] + [
        f"{c['model']}\t{c['method']}\t{c['status']}\t{c.get('seconds',0):.1f}\t{c['run']}"
        for c in report["cases"]
    ]
    (output / "summary.tsv").write_text("\n".join(lines) + "\n")
    print(
        f"[suite] passed={report['passed']} failed={report['failed']} summary={summary}",
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "analysis"
        / f"appworld_smoke_suite_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}",
    )
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or len(set(args.methods)) != len(
        args.methods
    ):
        parser.error("Duplicate models/methods")
    report = run_suite(args.models, args.methods, args.output, args.seed)
    raise SystemExit(
        130 if report["status"] == "interrupted" else int(bool(report["failed"]))
    )


if __name__ == "__main__":
    main()
