#!/usr/bin/env python3
"""
Download Google's `google/glr-v4` (`glr_head_large`) TFLite checkpoint and metadata
into %LOCALAPPDATA%/gnm-native-cache/glr_head_large (outside OneDrive).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "google/glr-v4"
TARGET_PREFIX = "v4_0/tflite/glr_head_large/"
FILES = ("checksums.sha256", "metadata.json", "model.tflite")


def default_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache" / "glr_head_large"
    return Path.home() / ".cache" / "gnm-native-cache" / "glr_head_large"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(cache_dir: Path, checksum_file: Path) -> None:
    print(f"Verifying checksums using {checksum_file.name}...")
    verified = 0
    for raw_line in checksum_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected_hash, rel_name = parts[0].lower(), parts[1].strip().lstrip("*").replace("\\", "/")
        candidate = cache_dir / Path(rel_name).name
        if not candidate.exists():
            continue
        actual_hash = sha256_file(candidate)
        if actual_hash != expected_hash:
            raise RuntimeError(f"SHA256 mismatch for {candidate}: expected {expected_hash}, got {actual_hash}")
        print(f"  OK: {candidate.name} ({actual_hash[:12]}...)")
        verified += 1
    if verified == 0:
        print("  Warning: no matching files found in checksums.sha256")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download google/glr-v4 (glr_head_large)")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args()

    cache_dir: Path = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = cache_dir / "_hf_download"

    for name in FILES:
        repo_file = TARGET_PREFIX + name
        dest = cache_dir / name
        print(f"Downloading {repo_file} -> {dest} ...")
        cached_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=repo_file,
                repo_type="model",
                local_dir=str(tmp_dir),
            )
        )
        if cached_path.resolve() != dest.resolve():
            shutil.copy2(cached_path, dest)
        print(f"  Ready: {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    checksum_file = cache_dir / "checksums.sha256"
    if checksum_file.exists() and not args.skip_checksum:
        verify_checksums(cache_dir, checksum_file)

    print(f"\nDone! glr_head_large assets cached at: {cache_dir}")


if __name__ == "__main__":
    main()
