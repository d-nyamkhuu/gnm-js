"""
Pinned upstream model files: repository, commit, path and SHA-256.

To move to a newer upstream release, change the revision and the hashes together, then rerun the
conversion scripts (their accuracy checks compare the result with the new TFLite model).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PinnedFile:
    repo_id: str
    revision: str
    path: str
    sha256: str


_GMR = ("google/gmr-v4", "d035e2875e132e7b82924862c5e05974b041364c")
_GLR = ("google/glr-v4", "e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a")

GMR_HEAD = (
    PinnedFile(
        *_GMR,
        "v4_0/tflite/gmr_head/metadata.json",
        "2f5a27643cbf29a6d534668f2228aa8b86e2d701e61c9c78d19225025dad15e8",
    ),
    PinnedFile(
        *_GMR,
        "v4_0/tflite/gmr_head/model.tflite",
        "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877",
    ),
)

GLR_HEAD_LARGE = (
    PinnedFile(
        *_GLR,
        "v4_0/tflite/glr_head_large/metadata.json",
        "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
    ),
    PinnedFile(
        *_GLR,
        "v4_0/tflite/glr_head_large/model.tflite",
        "78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc",
    ),
)

OPENXR_MAPPER = PinnedFile(
    "google/gnm-expression-mapper-v4",
    "90363294a9c1d3cefc2e983c6ab9e75ae34d178f",
    "v4_0/tflite/gnm_head_pca_to_openxr/model.tflite",
    "3ad858ea7c74dc6f01af3a76f442717d99de555d19616254a2271d0b5df97ea1",
)

YUNET = PinnedFile(
    "opencv/face_detection_yunet",
    "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
    "face_detection_yunet_2023mar.onnx",
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)

GNM_HEAD = PinnedFile(
    "google/gnm-v4",
    "8d61589a34a9d2edbaf29a36bf280421f3aab632",
    "v4_0/gnm_head.npz",
    "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
)
