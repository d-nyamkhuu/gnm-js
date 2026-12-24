# Asset Pipeline & Release Recipes (How-to Guide)

Maintainer recipes for regenerating derived `.glb` avatars, WebGPU/WGSL model weights, and publishing new `gnm-tracker` releases to npm and PyPI.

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

The web app's two Santas (`santa-cartoon.glb` and `santa.glb`) come from the desktop app's Santas. Their script needs Google's GNM head, which the first command downloads, and takes about a minute:

```bash
uv run --project native --all-extras gnm-tracker setup --gnm-head
uv run --project native --all-extras scripts/generate_santa_avatars.py
```

---

## 2. Regenerate Browser Model Weights (`glr_head_small`)

Run these in order: the WGSL export in step 2 needs both ONNX files from step 1.

You need these source files, all Apache 2.0:

| File | Where to get it |
| --- | --- |
| `glr_head_small/model.tflite` and `metadata.json` | [`google/glr-v4`](https://huggingface.co/google/glr-v4), folder `v4_0/tflite/glr_head_small/`. The current weights came from a `model.tflite` of 33,359,088 bytes, SHA-256 `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174`. |
| `gnm_head.npz` | `uv run --project native gnm-tracker setup --gnm-head`, or `python -m gnm_tracker.tools.download_assets --gnm-head` without a GPU |
| `gnm_head_pca_to_openxr/metadata.json` | [`google/gnm-expression-mapper-v4`](https://huggingface.co/google/gnm-expression-mapper-v4) |

### Step 1: Convert `glr_head_small/model.tflite` → FP32 and FP16 ONNX

The FP16 file is the browser's ONNX Runtime fallback. The FP32 file is only needed for step 2.

```bash
uv run --extra verify scripts/convert_glr_to_onnx.py \
  --tflite /path/to/glr_head_small/model.tflite \
  --out-fp32 /tmp/glr_head_small_fp32.onnx \
  --out-fp16 public/models/glr_head_small_fp16.onnx
```

### Step 2: Export Pure WGSL FP16 Graph & Weights (`public/models/glr_wgsl_*`)

```bash
uv run --extra verify scripts/export_wgsl_model.py \
  --onnx-fp32 /tmp/glr_head_small_fp32.onnx \
  --onnx-fp16 public/models/glr_head_small_fp16.onnx \
  --tflite /path/to/glr_head_small/model.tflite \
  --out-dir public/models
```

Both scripts compare their result with the TFLite model on the two sample photos. If the landmark error is above the limits (`--max-mean-px`, `--max-px`), they exit with an error and leave your existing files unchanged.

### Step 3: Slice `gnm_head.npz` (54 MB) → 876 KB GNM-729 Basis (`public/data/gnm_v4_landmarks.bin`)

This does not depend on steps 1 and 2.

```bash
uv run scripts/extract_gnm_729.py \
  --gnm-npz /path/to/gnm_head.npz \
  --glr-metadata /path/to/glr_head_small/metadata.json \
  --mapper-metadata /path/to/gnm_head_pca_to_openxr/metadata.json \
  --out-dir public/data
```

---

## 3. Build & Publish `gnm-tracker` to npm

Check types, run the tests and preview the package locally:

```bash
npm run typecheck
npm test
npm pack --dry-run
```

`npm test` runs three suites, which you can also run one at a time:

- `npm run test:sdk`: regressions in the tracker, fitter and avatar driver. Needs no GPU or camera.
- `npm run test:avatars`: the four `.glb` avatars, as in section 1.
- `npm run test:types`: builds `dist-lib/` and typechecks a small consumer project against the packed package.

Pushing any `v*` git tag triggers [`.github/workflows/publish-npm.yml`](../.github/workflows/publish-npm.yml), which typechecks, builds `dist-lib/`, verifies `gnm-tracker/core` has zero `three` imports, syncs `package.json` to the tag version, and publishes with provenance (`--provenance --access public`; prerelease tags like `v0.3.0-beta.1` publish under `next`):

```bash
git tag v0.2.2          # the next version; published versions can't be reused
git push origin v0.2.2
```

The workflow signs in with npm Trusted Publishing, so it needs no secret. Set it up once:

1. **Publish the first version by hand.** npm only accepts a trusted publisher for a package that already exists. From a clean checkout of `main`, run `npm login`, then `npm publish --access public`, and approve both with your 2FA.
2. **Add the trusted publisher** under the package's **Settings → Trusted Publisher** on npmjs.com: GitHub Actions, owner `d-nyamkhuu`, repository `gnm-tracker`, workflow `publish-npm.yml`, no environment. Also allow direct `npm publish`, because the workflow doesn't use staged publishing.
3. **Push a release tag within 2 days.** npm expires a new trusted publisher that hasn't published by then. The tag needs a newer version than the one you published by hand.

Leave the `NPM_TOKEN` secret unset: if it exists, the workflow uses it instead, and npm is ending direct publishing with tokens in January 2027.

---

## 4. Publish `gnm-tracker` to PyPI

The same `v*` tag also triggers [`.github/workflows/publish-pypi.yml`](../.github/workflows/publish-pypi.yml), so both packages are released with the same version. It builds the wheel and source package from `native/`, runs the native tests against the installed wheel, and publishes to PyPI. The two workflows are independent: one can succeed when the other fails.

- **Prereleases:** Python has its own spelling, so `v0.3.0-beta.1` is published as `0.3.0b1`. Use `alpha`, `beta` or `rc`. Other names, such as `-next.1`, work on npm but stop the PyPI build.
- **Dry run:** start the workflow by hand from the **Actions** tab. It only builds and tests unless you clear `dry_run`.
- **Versions are final:** PyPI never accepts the same version twice, even after you delete it.

Authentication supports either:
1. **PyPI Trusted Publishing (OIDC)**, with no secret. Before the first release, add a pending publisher at [pypi.org/manage/account/publishing](https://pypi.org/manage/account/publishing/) with project `gnm-tracker`, owner `d-nyamkhuu`, repository `gnm-tracker`, workflow `publish-pypi.yml` and no environment, or
2. A `PYPI_API_TOKEN` secret in the same place as `NPM_TOKEN`. If it is set, it is used instead of Trusted Publishing.
