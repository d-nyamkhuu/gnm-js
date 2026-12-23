#!/usr/bin/env python3
"""
Download lightweight supporting assets for the GNM-Native desktop app into
%LOCALAPPDATA%/gnm-native-cache (outside OneDrive):
  1. Google `gnm-expression-mapper-v4` (383 PCA -> 68 OpenXR MLP, ~2.7 MB)
  2. OpenCV YuNet face detector ONNX (~230 KB, optional fallback to Haar)
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def cache_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache"
    return Path.home() / ".cache" / "gnm-native-cache"


def download_single(repo_id: str, target_rel: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"Already cached: {dest} ({dest.stat().st_size / 1024:.1f} KiB)")
        return dest

    tmp_dir = dest.parent / "_hf_tmp"
    print(f"Downloading {repo_id}:{target_rel} -> {dest} ...")
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=target_rel,
            repo_type="model",
            local_dir=str(tmp_dir),
        )
    )
    shutil.copy2(cached, dest)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  Ready: {dest} ({dest.stat().st_size / 1024:.1f} KiB)")
    return dest


def download_openxr_mapper(root: Path) -> None:
    repo_id = "google/gnm-expression-mapper-v4"
    preferred = "v4_0/tflite/gnm_head_pca_to_openxr/model.tflite"
    dest = root / "openxr_mapper" / "model.tflite"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Already cached: {dest} ({dest.stat().st_size / 1024:.1f} KiB)")
        return
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    if preferred in files:
        target = preferred
    else:
        cands = [f for f in files if "pca_to_openxr" in f and f.endswith("model.tflite")]
        if not cands:
            raise RuntimeError(f"Cannot locate mapper model.tflite in {repo_id}: {files}")
        target = cands[0]
    download_single(repo_id, target, dest)


def download_yunet(root: Path) -> None:
    repo_id = "opencv/face_detection_yunet"
    dest = root / "face_detector" / "face_detection_yunet_2023mar.onnx"
    if dest.exists() and dest.stat().st_size > 50_000:
        print(f"Already cached: {dest} ({dest.stat().st_size / 1024:.1f} KiB)")
        return
    try:
        api = HfApi()
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        cands = [f for f in files if f.endswith("2023mar.onnx")]
        if not cands:
            cands = [f for f in files if f.endswith(".onnx") and "int8" not in f.lower()]
        if not cands:
            print(f"Warning: No ONNX YuNet model found in {repo_id} ({files}); app will fall back to Haar cascade.")
            return
        download_single(repo_id, cands[0], dest)
    except Exception as exc:
        print(f"Warning: Failed to download YuNet ({exc}); app will fall back to OpenCV Haar cascade.")


def main() -> None:
    root = cache_root()
    download_openxr_mapper(root)
    download_yunet(root)
    print(f"\nDone! Supporting assets ready under: {root}")


if __name__ == "__main__":
    main()
