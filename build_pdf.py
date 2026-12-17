"""Optionally print the standalone Persian HTML report to PDF using Chromium."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parent
    output = root / "outputs" / "report_fa.pdf"
    candidates = [shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("msedge"),
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    browser = next((p for p in candidates if p and Path(p).exists()), None)
    if not browser:
        raise SystemExit("Chrome/Chromium/Edge not found. Open report_fa.html and print to PDF.")
    temp_root = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp" / "opencode"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="movielens-print-", dir=temp_root) as profile:
        temporary = output.with_name("report_fa_print.pdf")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--no-first-run", "--user-data-dir=" + profile,
                        "--print-to-pdf=" + str(temporary),
                        (root / "outputs" / "report_fa.html").as_uri()],
                       timeout=90, check=True, capture_output=True)
    assert temporary.exists() and temporary.stat().st_size > 1000
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
