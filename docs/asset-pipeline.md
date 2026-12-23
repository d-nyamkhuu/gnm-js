# Asset Pipeline & Release Recipes (How-to Guide)

Maintainer recipes for regenerating derived `.glb` avatars, WebGPU/WGSL model weights, and publishing new `gnm-js` releases to npm.

> End users do not need to run these steps — prebuilt web assets are already committed under `public/`.

---

## Prerequisites

- **Python tooling:** [`uv`](https://docs.astral.sh/uv/) (reads root `pyproject.toml` + `uv.lock`; run `uv sync` once or let `uv run` auto-provision `.venv`).
- **Node.js 18+ & npm** for avatar tests and library builds.

---

## 1. Regenerate & Test the 4 Stylized `.glb` Avatars

Updates `public/avatars/avatar1.glb`–`avatar4.glb` (`Bloop`, `Ribbit`, `Mochi`, `Zorp`) used by both the web app and the native desktop app:

```bash
uv run scripts/generate_stylized_avatars.py
npm run test:avatars
```

`npm run test:avatars` verifies every exported `.glb` against the 68-channel Khronos OpenXR order and exercises each expression in both direct and mirrored modes.

---

## 2. Regenerate Browser Model Weights (`glr_head_small`)

### Export Pure WGSL FP16 Graph & Weights (`public/models/glr_wgsl_*`)

```bash
uv run scripts/export_wgsl_model.py \
  --onnx-fp32 /tmp/glr_head_small_fp32.onnx \
  --onnx-fp16 public/models/glr_head_small_fp16.onnx \
  --tflite /path/to/glr_head_small/model.tflite \
  --out-dir public/models
```

### Slice `gnm_head.npz` (54 MB) → 876 KB GNM-729 Basis (`public/data/gnm_v4_landmarks.bin`)

```bash
uv run scripts/extract_gnm_729.py \
  --gnm-npz /path/to/gnm_head.npz \
  --glr-metadata /path/to/glr_head_small/metadata.json \
  --mapper-metadata /path/to/gnm_head_pca_to_openxr/metadata.json \
  --out-dir public/data
```

### Convert `glr_head_small/model.tflite` → FP16 ONNX Fallback

```bash
# Add `--extra verify` when passing `--verify-images` to compare against LiteRT/TFLite
uv run --extra verify scripts/convert_glr_to_onnx.py \
  --tflite /path/to/glr_head_small/model.tflite \
  --out-fp32 /tmp/glr_head_small_fp32.onnx \
  --out-fp16 public/models/glr_head_small_fp16.onnx \
  --verify-images public/samples/image_01.jpg public/samples/image_03.jpg
```

---

## 3. Build & Publish `gnm-js` to npm

Verify types and build `dist-lib/` locally:

```bash
npm run typecheck
npm run build:lib
npm pack --dry-run
```

Pushing any `v*` git tag triggers [`.github/workflows/publish-npm.yml`](../.github/workflows/publish-npm.yml), which typechecks, builds `dist-lib/`, verifies `gnm-js/core` has zero `three` imports, syncs `package.json` to the tag version, and publishes with provenance (`--provenance --access public`; prerelease tags like `v0.3.0-beta.1` publish under `next`):

```bash
git tag v0.2.1
git push origin v0.2.1
```

Authentication supports either:
1. **npm Trusted Publishing (OIDC)** configured on npmjs.com for this repository (no secret required), or
2. An `NPM_TOKEN` automation token under **GitHub Repository Settings → Secrets and variables → Actions**.
