"""Create a portable submission without raw data, caches, or notebook rerun artifacts."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import hashlib
import json


def main():
    root = Path(__file__).resolve().parent
    verification = json.loads((root / "outputs" / "artifacts" / "verification.json").read_text(encoding="utf-8"))
    if verification["status"] != "passed" or not verification["notebook_all_cells_executed"]:
        raise SystemExit("Execute the notebook and verify outputs before packaging")
    excluded = {"data", ".venv", "__pycache__", "notebook_run", ".ipynb_checkpoints"}
    files = sorted(path for path in root.rglob("*") if path.is_file() and
                   not excluded.intersection(path.relative_to(root).parts) and
                   path.name != "submission_manifest.json" and path.suffix not in [".zip", ".pyc"])
    manifest = {"review_version": 2, "raw_data_included": False, "files": [
        {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]}
    manifest_path = root / "outputs" / "artifacts" / "submission_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    files.append(manifest_path)
    target = root.parent / "movielens_project_submission_v2.zip"
    temporary = target.with_suffix(".building")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path(root.name) / path.relative_to(root))
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
    temporary.replace(target)
    print(f"Verified archive: {target}\nFiles: {len(files)}\nBytes: {target.stat().st_size}")


if __name__ == "__main__":
    main()
