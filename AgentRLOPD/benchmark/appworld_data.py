"""Download the official encrypted 0.1.0 bundle, verify SHA, prepare real IDs.

Run download in the independent appworld environment; prepare in the existing
training environment (PyArrow). No HuggingFace or synthetic placeholder tasks.
"""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import urllib.request

from agent_system.appworld_protocol import (
    BUNDLE_BYTES,
    BUNDLE_SHA256,
    BUNDLE_URL,
    ENGINE_VERSION,
    PROTOCOL,
    SPLITS,
    data_identity,
    sha,
    task_ids,
)
from benchmark.scienceworld_io import locked, atomic_target, write_json


def download(root, bundle=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if version("appworld") != ENGINE_VERSION:
        raise ValueError(f"Install appworld=={ENGINE_VERSION}")
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.utils import unpack_bundle

    with locked(root / "download.lock"):
        path = root / "downloads/data-0.1.0.bundle"
        path.parent.mkdir(exist_ok=True)
        if bundle:
            path = Path(bundle).resolve()
        elif not path.exists():
            print(
                f"[appworld] download {BUNDLE_URL} ({BUNDLE_BYTES} bytes)", flush=True
            )
            with atomic_target(path) as tmp:
                with urllib.request.urlopen(
                    BUNDLE_URL, timeout=120
                ) as response, tmp.open("wb") as f:
                    while chunk := response.read(1024 * 1024):
                        f.write(chunk)
                if tmp.stat().st_size != BUNDLE_BYTES or sha(tmp) != BUNDLE_SHA256:
                    raise ValueError("Bundle SHA mismatch")
        if path.stat().st_size != BUNDLE_BYTES or sha(path) != BUNDLE_SHA256:
            raise ValueError("Bundle SHA mismatch")
        if not (root / "data").exists():
            with tempfile.TemporaryDirectory(prefix=".unpack-", dir=root) as tmp:
                unpack_bundle(
                    bundle_file_path=str(path),
                    base_directory=tmp,
                    password=PASSWORD,
                    salt=SALT,
                )
                data_identity(tmp)  # Validate all splits before promotion.
                os.replace(Path(tmp) / "data", root / "data")
        identity = data_identity(root)
        record = root / "source_manifest.json"
        if record.exists() and json.loads(record.read_text()) != identity:
            raise ValueError("Existing data differs; not overwritten")
        write_json(record, identity)
    return identity


def prepare(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root).resolve()
    folder = root / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    with locked(root / "prepare.lock"):
        identity = data_identity(root)
        source = json.loads((root / "source_manifest.json").read_text())
        if identity != source:
            raise ValueError("AppWorld data fingerprint changed")
        for name in (*SPLITS, "dev_smoke"):
            split = "dev" if name == "dev_smoke" else name
            ids = task_ids(root, split)
            if name == "dev_smoke":
                ids = ids[:8]
            rows = [
                dict(
                    data_source="appworld",
                    prompt=[
                        dict(
                            role="user",
                            content="Interact with AppWorld to complete the task.",
                        )
                    ],
                    ability="agent",
                    env_kwargs=dict(task_id=task, split=split),
                    extra_info=dict(index=i, split=split),
                )
                for i, task in enumerate(ids)
            ]
            path = folder / f"{name}.parquet"
            meta = folder / f"{name}.manifest.json"
            expected = dict(
                protocol=PROTOCOL,
                data_tree_sha256=identity["data_tree_sha256"],
                task_ids=ids,
                row_count=len(ids),
            )
            if meta.exists():
                saved = json.loads(meta.read_text())
                if (
                    any(saved.get(k) != v for k, v in expected.items())
                    or not path.exists()
                    or sha(path) != saved["parquet_sha256"]
                ):
                    raise ValueError(f"Prepared data differs: {path}")
            else:
                if path.exists():
                    raise FileExistsError(path)
                with atomic_target(path) as tmp:
                    pq.write_table(pa.Table.from_pylist(rows), tmp)
                write_json(meta, {**expected, "parquet_sha256": sha(path)})
    return identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.getenv("APPWORLD_ROOT", "/gemini/space/sqs1/datasets/appworld")
        ),
    )
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--bundle",
        type=Path,
        help="Manually transferred official bundle; still checks fixed SHA",
    )
    a = p.parse_args()
    print(
        json.dumps(
            download(a.root, a.bundle) if a.download else prepare(a.root), indent=2
        )
    )


if __name__ == "__main__":
    main()
