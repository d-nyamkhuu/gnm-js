#!/usr/bin/env python3
"""
Download Google's `google/gmr-v4` (gmr_head) TFLite checkpoint and metadata
into a local cache directory outside OneDrive (%LOCALAPPDATA%/gnm-native-cache/gmr_head).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "google/gmr-v4"
TARGET_PREFIX = "v4_0/tflite/gmr_head/"


def default_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache" / "gmr_head"
    return Path.home() / ".cache" / "gnm-native-cache" / "gmr_head"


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
            # Also try exact relative path under cache_dir
            candidate = cache_dir / rel_name
        if not candidate.exists():
            continue
        actual_hash = sha256_file(candidate)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA256 mismatch for {candidate}: expected {expected_hash}, got {actual_hash}"
            )
        print(f"  OK: {candidate.name} ({actual_hash[:12]}...)")
        verified += 1
    if verified == 0:
        print("  Warning: no matching files found in checksums.sha256")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download google/gmr-v4 (gmr_head)")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=default_cache_dir(),
        help="Destination directory for model files (default: %%LOCALAPPDATA%%/gnm-native-cache/gmr_head)",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip SHA256 verification even if checksums.sha256 is present",
    )
    args = parser.parse_args()

    cache_dir: Path = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Listing files in Hugging Face repo '{REPO_ID}'...")

    api = HfApi()
    all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="model")
    matching = [f for f in all_files if f.startswith(TARGET_PREFIX)]
    if not matching:
        # Fallback: show files containing gmr_head
        matching = [f for f in all_files if "gmr_head" in f and "tflite" in f]
    if not matching:
        raise RuntimeError(
            f"Could not find gmr_head TFLite files in {REPO_ID}. Available files:\n"
            + "\n".join(all_files)
        )

    print("Found files:")
    for f in matching:
        print(f"  - {f}")

    # Also check for top-level or prefix checksums.sha256
    checksum_candidates = [
        f for f in all_files if f.endswith("checksums.sha256") and (f.startswith(TARGET_PREFIX) or "/" not in f)
    ]
    to_download = list(dict.fromkeys(matching + checksum_candidates))

    downloaded_paths: list[Path] = []
    for repo_file in to_download:
        name = Path(repo_file).name
        dest = cache_dir / name
        print(f"\nDownloading {repo_file} -> {dest} ...")
        cached_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=repo_file,
                repo_type="model",
                local_dir=str(cache_dir / "_hf_download"),
            )
        )
        # Move/copy cleanly into cache_dir/<filename> if nested
        if cached_path.resolve() != dest.resolve():
            shutil.copy2(cached_path, dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  Ready: {dest} ({size_mb:.2f} MB)")
        downloaded_paths.append(dest)

    # Clean up temp nested directory if created
    hf_tmp = cache_dir / "_hf_download"
    if hf_tmp.exists():
        shutil.rmtree(hf_tmp, ignore_errors=True)

    checksum_file = cache_dir / "checksums.sha256"
    if checksum_file.exists() and not args.skip_checksum:
        verify_checksums(cache_dir, checksum_file)

    print(f"\nDone! gmr_head assets cached at: {cache_dir}")


if __name__ == "__main__":
    main()
