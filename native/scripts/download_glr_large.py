#!/usr/bin/env python3
"""
Download Google's `glr_head_large` TFLite model and metadata at the pinned commit into
%LOCALAPPDATA%/gnm-native-cache/glr_head_large (outside OneDrive), verifying every SHA-256.
"""

from __future__ import annotations

from _common import run_model_download
from model_pins import GLR_HEAD_LARGE

if __name__ == "__main__":
    run_model_download("glr_head_large", GLR_HEAD_LARGE)
