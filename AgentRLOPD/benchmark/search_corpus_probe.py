"""Read a bounded first JSON record, recognizing the official gzip/tar corpus.

Stdlib only. Never extract to disk, load a dataset cache, scan the corpus, or
start a retriever. A matching first record does not attest all corpus rows.
"""
import argparse
import bz2
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "analysis/search_corpus_official_header_20261015.json"
RECORD_LIMIT = 1024 * 1024


def read_record(stream):
    first = stream.readline(RECORD_LIMIT + 1)
    if len(first) > RECORD_LIMIT:
        raise ValueError("First record exceeds the 1 MiB inspection limit")
    row = json.loads(first)
    if not isinstance(row, dict):
        raise ValueError("First JSON record is not an object")
    return {"first_record_sha256": hashlib.sha256(first).hexdigest(),
            "first_record_keys": sorted(row), "first_record_id": row.get("id"),
            "first_record_title": str(row.get("title", ""))[:200],
            "first_record_valid_json": True}


def corpus_probe(path, reference=None):
    path = Path(path)
    result = {"path": str(path), "resolved_path": str(path.resolve()),
              "is_symlink": path.is_symlink(), "full_scan_or_alignment_verified": False}
    try:
        result["bytes"] = path.stat().st_size
        with path.open("rb") as stream:
            header = stream.read(32)
        result["first_32_bytes_hex"] = header.hex()
        opener, kind = open, "plain_or_unknown"
        for magic, name, candidate in ((b"\x1f\x8b", "gzip", gzip.open),
                                        (b"BZh", "bzip2", bz2.open),
                                        (b"\xfd7zXZ\x00", "xz", lzma.open)):
            if header.startswith(magic):
                opener, kind = candidate, name
                break
        result["detected_container"] = kind
        if header.startswith(b"\x28\xb5\x2f\xfd"):
            result["detected_container"] = "zstandard"
            raise ValueError("Zstandard detected; no optional decompressor imported")
        if header.startswith((b"PAR1", b"ARROW1", b"PK\x03\x04", b"\x80\x04", b"\x80\x05")):
            result["detected_container"] = "binary_non_json_header"
            raise ValueError("Binary header; not interpreted as JSON or deserialized")
        with opener(path, "rb") as stream:
            block = stream.read(512)
            try:
                first_header = tarfile.TarInfo.frombuf(block, "utf-8", "strict")
                is_tar = True
            except (tarfile.HeaderError, UnicodeError):
                is_tar = False
            stream.seek(0)
            if is_tar:
                result["detected_container"] = "tar" if kind == "plain_or_unknown" else kind + "+tar"
                result["tar_first_header_sha256"] = hashlib.sha256(block).hexdigest()
                if not first_header.isfile():
                    raise ValueError("First tar member is not a regular file; not scanning further")
                # r: plus a compressed file object supports gzip/bzip2/xz wrappers.
                # Stream mode bounds reads if a malformed member claims a huge size.
                with tarfile.open(fileobj=stream, mode="r|") as archive:
                    member = archive.next()
                    if member is None or not member.isfile():
                        raise ValueError("First tar member is not a regular file; not scanning further")
                    result["tar_first_member_name"] = member.name
                    result["tar_member_bytes"] = member.size
                    with archive.extractfile(member) as contents:
                        result.update(read_record(contents))
            else:
                result.update(read_record(stream))
        if reference:
            for actual, expected in (("tar_first_header_sha256", "tar_first_header_sha256"),
                                      ("tar_member_bytes", "tar_member_bytes"),
                                      ("first_record_sha256", "first_record_sha256")):
                result[actual + "_matches_official_prefix"] = result.get(actual) == reference.get(expected)
    except (OSError, ValueError, EOFError, lzma.LZMAError, tarfile.TarError) as exc:
        result.update(first_record_valid_json=False, error=f"{type(exc).__name__}: {exc}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path(os.getenv("SEARCH_DATA", "/gemini/space/sqs1/datasets/searchR1")) / "wiki-18.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/search_corpus_container_probe.json")
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text())
    result = corpus_probe(args.corpus, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[probe] saved {args.output}; no corpus extraction, full scan or dataset load")


if __name__ == "__main__":
    main()
