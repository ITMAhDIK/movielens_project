from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DEFAULT_DEST = Path("data/raw/online_retail_ii")
ARCHIVE_NAME = "online_retail_ii.zip"
EXPECTED_WORKBOOK = "online_retail_II.xlsx"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: Path, url: str = DATASET_URL) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / ARCHIVE_NAME
    workbook_path = destination / EXPECTED_WORKBOOK
    if workbook_path.exists() and workbook_path.stat().st_size > 1_000_000:
        print(f"Dataset already exists: {workbook_path}")
        return workbook_path

    temporary_path = archive_path.with_suffix(".zip.part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "OnlineRetailII-DataMining-Project/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            with temporary_path.open("wb") as output:
                shutil.copyfileobj(response, output)
        if not zipfile.is_zipfile(temporary_path):
            raise ValueError("Downloaded file is not a valid ZIP archive.")
        with zipfile.ZipFile(temporary_path) as archive:
            members = [
                item for item in archive.infolist()
                if Path(item.filename).name.lower() == EXPECTED_WORKBOOK.lower()
            ]
            if not members:
                raise FileNotFoundError(
                    f"{EXPECTED_WORKBOOK} was not found inside the UCI archive."
                )
            member = members[0]
            if member.file_size < 1_000_000:
                raise ValueError("Workbook is unexpectedly small; refusing extraction.")
            # Extract only the expected workbook, never arbitrary archive paths.
            with archive.open(member) as source, workbook_path.open("wb") as target:
                shutil.copyfileobj(source, target)
    finally:
        temporary_path.unlink(missing_ok=True)

    archive_path.unlink(missing_ok=True)
    print(f"Downloaded workbook: {workbook_path}")
    print(f"SHA-256: {sha256_file(workbook_path)}")
    return workbook_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UCI Online Retail II.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--url", default=DATASET_URL)
    args = parser.parse_args()
    download_dataset(args.dest, args.url)


if __name__ == "__main__":
    main()
