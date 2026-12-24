"""Locations of cached models and of the compact GNM-729 landmark basis (no GPU imports)."""

from __future__ import annotations

import os
from pathlib import Path

GNM_DATA_DIR_ENV = "GNM_DATA_DIR"
GNM_DATA_FILES = ("gnm_v4_landmarks.json", "gnm_v4_landmarks.bin")


def default_cache_root() -> Path:
    # Still uses the project's old name, so existing engines are found.
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "gnm-native-cache"
    return Path.home() / ".cache" / "gnm-native-cache"


def default_mapper_path() -> Path:
    return default_cache_root() / "openxr_mapper" / "model.tflite"


def _repo_data_dir() -> Path:
    # <repo>/native/gnm_tracker/app/paths.py -> <repo>/public/data
    return Path(__file__).resolve().parents[3] / "public" / "data"


def resolve_gnm_data_dir(data_dir: str | Path | None = None) -> Path:
    """
    Find the folder holding `gnm_v4_landmarks.json` + `.bin` (needed by GLR engines only).

    An explicit `data_dir`, or else `$GNM_DATA_DIR`, is used as given and never silently
    replaced. Without either, the source checkout's `public/data` and then
    `<cache root>/gnm_data` are tried.
    """
    env = os.environ.get(GNM_DATA_DIR_ENV)
    if data_dir is not None:
        candidates = [("gnm_data_dir argument", Path(data_dir))]
    elif env:
        candidates = [(f"${GNM_DATA_DIR_ENV}", Path(env))]
    else:
        candidates = [
            ("source checkout", _repo_data_dir()),
            ("model cache", default_cache_root() / "gnm_data"),
        ]

    for _, path in candidates:
        if all((path / name).is_file() for name in GNM_DATA_FILES):
            return path

    tried = "\n".join(f"  - {label}: {path}" for label, path in candidates)
    raise FileNotFoundError(
        f"GNM landmark basis not found ({' + '.join(GNM_DATA_FILES)}). Tried:\n{tried}\n"
        f"Copy both files from the gnm-tracker repository's public/data folder, then pass "
        f"gnm_data_dir=<folder> or set {GNM_DATA_DIR_ENV}."
    )
