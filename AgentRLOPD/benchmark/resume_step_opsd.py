"""Compatibility entry point for resuming an interrupted StepOPSD run."""

import sys
from pathlib import Path

from benchmark.resume_alfworld import HYDRA_PREFIX, build_resume_command as _build_resume_command
from benchmark.resume_alfworld import main as _main


def build_resume_command(run_dir: Path) -> tuple[list[str], int]:
    return _build_resume_command(run_dir, "stepopsd")


if __name__ == "__main__":
    raise SystemExit(_main(["stepopsd", *sys.argv[1:]]))
