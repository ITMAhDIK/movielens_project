#!/usr/bin/env python3
"""Safely extract and stream-validate a locally downloaded Yelp JSON dataset.

This script intentionally does not download the data: Yelp requires users to
accept its current Data Agreement and may issue temporary download URLs.
Raw data and the generated manifest belong in the ignored local data/private/
directory and must not be committed to Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

EXPECTED = {
    "review": {"review_id", "user_id", "business_id", "stars", "date", "text"},
    "business": {"business_id", "name", "city", "state", "categories", "stars", "review_count"},
    "user": {"user_id", "review_count", "yelping_since", "average_stars"},
    "checkin": {"business_id", "date"},
    "tip": {"user_id", "business_id", "text", "date"},
}


def safe_extract(archive_path: Path, destination: Path) -> None:
    """Extract regular files/directories only; reject traversal and links."""
    root = destination.resolve()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Could not read archive member: {member.name}")
                with source, target.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
            else:
                raise ValueError(f"Unsupported archive member type: {member.name!r}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_jsonl(path: Path, required: set[str]) -> dict[str, Any]:
    rows = 0
    first_keys: set[str] | None = None
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
            if first_keys is None:
                first_keys = set(record)
                missing = required - first_keys
                if missing:
                    raise ValueError(f"{path.name}: missing expected fields: {sorted(missing)}")
            rows += 1
    if rows == 0:
        raise ValueError(f"{path.name}: file contains no records")
    return {"rows": rows, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Yelp JSON .tgz/.tar.gz downloaded from Yelp")
    parser.add_argument("--destination", type=Path, default=Path("data/private/yelp/extracted"))
    parser.add_argument("--manifest", type=Path, default=Path("data/private/yelp/manifest.json"))
    args = parser.parse_args()

    archive = args.archive.expanduser().resolve()
    if not archive.is_file():
        parser.error(f"Archive not found: {archive}")
    args.destination.mkdir(parents=True, exist_ok=True)
    safe_extract(archive, args.destination)

    discovered: dict[str, Path] = {}
    for kind in EXPECTED:
        candidates = sorted(args.destination.rglob(f"*{kind}.json"))
        if candidates:
            discovered[kind] = candidates[0]

    missing = sorted(set(EXPECTED) - set(discovered))
    if missing:
        raise SystemExit(
            "Extraction completed, but these expected JSONL files were not found: "
            + ", ".join(missing)
            + ". Inspect the extracted archive and check the Yelp download format."
        )

    manifest = {
        "source": "Yelp Open Dataset",
        "archive_name": archive.name,
        "archive_sha256": sha256_file(archive),
        "files": {
            kind: {"relative_path": str(path.relative_to(args.destination)),
                   **validate_jsonl(path, EXPECTED[kind])}
            for kind, path in discovered.items()
        },
        "note": "Local validation metadata only. Do not publish without checking Yelp's current Data Agreement.",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v["rows"] for k, v in manifest["files"].items()}, indent=2))
    print(f"Manifest saved locally: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
