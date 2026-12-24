#!/usr/bin/env python3
"""
Download Google's `gmr_head` TFLite model and metadata at the pinned commit into
%LOCALAPPDATA%/gnm-native-cache/gmr_head (outside OneDrive), verifying every SHA-256.
"""

from __future__ import annotations

from _common import run_model_download
from model_pins import GMR_HEAD

if __name__ == "__main__":
    run_model_download("gmr_head", GMR_HEAD)
