"""Download and unpack BIRD dev into data/bird/dev (gitignored).

Usage: uv run python scripts/fetch_bird.py [--keep-zip]

BIRD (https://bird-bench.github.io) is licensed CC BY-SA 4.0. Databases are not committed;
only split membership (question ids) is.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
DEV_SIZE = 346_207_293
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "bird" / "dev"


def download(url: str, dest: Path, expected_size: int) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        print(f"already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
        done, next_report = 0, 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if done >= next_report:
                print(f"  {done / 1e6:7.1f} / {expected_size / 1e6:.1f} MB", flush=True)
                next_report += 50_000_000
    if tmp.stat().st_size != expected_size:
        sys.exit(f"size mismatch for {url}: got {tmp.stat().st_size}, expected {expected_size}")
    tmp.rename(dest)


def unpack(zip_path: Path) -> None:
    staging = OUT.parent / "_staging"
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(staging)
    (dev_json,) = (p for p in staging.rglob("dev.json") if "__MACOSX" not in p.parts)
    src_dir = dev_json.parent
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for p in src_dir.iterdir():
        if p.name == "dev_databases.zip":
            with zipfile.ZipFile(p) as z:
                z.extractall(OUT)
        elif p.is_file():
            shutil.copy2(p, OUT / p.name)
    shutil.rmtree(staging)
    for junk in OUT.rglob("__MACOSX"):
        shutil.rmtree(junk)
    dbs = sorted(OUT.rglob("*.sqlite"))
    print(f"unpacked to {OUT}: {len(dbs)} databases")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()
    zip_path = RAW / "bird_dev.zip"
    download(DEV_URL, zip_path, DEV_SIZE)
    unpack(zip_path)
    if not args.keep_zip:
        zip_path.unlink()


if __name__ == "__main__":
    main()
