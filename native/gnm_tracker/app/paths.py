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


def asset_path(relative: str) -> Path:
    """
    An avatar, sample or data file, e.g. `asset_path("samples/clip_01.mp4")`.

    A source checkout uses the web app's `public/` folder. The build copies the same files into
    `gnm_tracker/assets` for installed packages (see `native/pyproject.toml`).
    """
    checkout = Path(__file__).resolve().parents[3] / "public" / relative
    return checkout if checkout.exists() else Path(__file__).resolve().parents[1] / "assets" / relative


def resolve_gnm_data_dir(data_dir: str | Path | None = None) -> Path:
    """
    Find the folder holding `gnm_v4_landmarks.json` + `.bin` (needed by GLR engines only).

    An explicit `data_dir`, or else `$GNM_DATA_DIR`, is used as given and never silently
    replaced. Without either, the bundled data and then `<cache root>/gnm_data` are tried.
    """
    env = os.environ.get(GNM_DATA_DIR_ENV)
    if data_dir is not None:
        candidates = [("gnm_data_dir argument", Path(data_dir))]
    elif env:
        candidates = [(f"${GNM_DATA_DIR_ENV}", Path(env))]
    else:
        candidates = [
            ("bundled data", asset_path("data")),
            ("model cache", default_cache_root() / "gnm_data"),
        ]

    for _, path in candidates:
        if all((path / name).is_file() for name in GNM_DATA_FILES):
            return path

    tried = "\n".join(f"  - {label}: {path}" for label, path in candidates)
    raise FileNotFoundError(
        f"GNM landmark basis not found ({' + '.join(GNM_DATA_FILES)}). Tried:\n{tried}\n"
        f"Reinstall gnm-tracker, or copy both files from the repository's public/data folder and pass "
        f"gnm_data_dir=<folder> or set {GNM_DATA_DIR_ENV}."
    )
