"""Launch the official HTTP application with a recorded log-only compatibility fix."""

import argparse
from pathlib import Path
import sys


def main():
    # Server cwd is the data root and PYTHONPATH is intentionally empty.
    # Only add this exact checkout; the AppWorld CPU env never installs the GPU repo.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark.appworld_runtime_compat import install

    compatibility = install()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--no-access-log", action="store_true")
    parser.add_argument("--log-level", default="warning")
    args = parser.parse_args()
    import uvicorn

    print(f"[appworld] logging compatibility={compatibility}", flush=True)
    uvicorn.run(
        "appworld.serve.environment:app",
        fd=args.fd,
        access_log=not args.no_access_log,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
