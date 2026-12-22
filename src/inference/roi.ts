/**
 * Axis-aligned ROI utilities matching `google/GNM`
 * `gnm/prediction/predictors/core/region_of_interest.py` (FIT_ASPECT_RATIO,
 * constant zero padding, expansion_factor = 0.2).
 */

export interface Rect2D {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CropRoi {
  /** Source rectangle in input image pixels (may extend outside image bounds). */
  source: Rect2D;
  /** Destination square size in pixels (448 for GLR v4). */
  destSize: number;
  /** Scale factor: destSize / source.width (square ROI). */
  scale: number;
}

/**
 * Builds a square ROI from an arbitrary bounding box with `expansionFactor`
 * matching GNM `ROIFramingPolicy.FIT_ASPECT_RATIO`.
 */
export function buildSquareRoiFromBox(
  box: Rect2D,
  destSize: number,
  expansionFactor = 0.2
): CropRoi {
  const cx = box.x + box.width * 0.5;
  const cy = box.y + box.height * 0.5;
  const side = Math.max(box.width, box.height, 16) * (1.0 + expansionFactor);
  return {
    source: {
      x: cx - side * 0.5,
      y: cy - side * 0.5,
      width: side,
      height: side,
    },
    destSize,
    scale: destSize / side,
  };
}

/**
 * Builds a tight bounding box from 2D landmark coordinates `[N * 2]` and expands
 * it into the next frame's square ROI.
 */
export function buildRoiFromLandmarks(
  imageCoords: Float32Array,
  numLandmarks: number,
  destSize: number,
  expansionFactor = 0.2
): CropRoi | null {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let validCount = 0;

  for (let i = 0; i < numLandmarks; i++) {
    const x = imageCoords[i * 2];
    const y = imageCoords[i * 2 + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    validCount++;
  }

  if (validCount < 16) return null;
  const w = maxX - minX;
  const h = maxY - minY;
  if (w < 8 || h < 8) return null;

  return buildSquareRoiFromBox({ x: minX, y: minY, width: w, height: h }, destSize, expansionFactor);
}

/**
 * Default centered portrait ROI used to bootstrap GLR when no prior landmarks exist.
 */
export function buildInitialCenteredRoi(
  imgWidth: number,
  imgHeight: number,
  destSize: number
): CropRoi {
  const side = Math.min(imgWidth, imgHeight) * 0.92;
  const cx = imgWidth * 0.5;
  const cy = imgHeight * 0.48;
  return {
    source: {
      x: cx - side * 0.5,
      y: cy - side * 0.5,
      width: side,
      height: side,
    },
    destSize,
    scale: destSize / side,
  };
}

/**
 * Maps ROI pixel coordinates `[N * 2]` to full-image pixel coordinates `[N * 2]`.
 */
export function mapRoiToImageCoords(
  roiCoords: Float32Array,
  roi: CropRoi,
  outImageCoords: Float32Array
): void {
  const invScale = 1.0 / roi.scale;
  const sx = roi.source.x;
  const sy = roi.source.y;
  const n = roiCoords.length >>> 1;
  for (let i = 0; i < n; i++) {
    outImageCoords[i * 2] = sx + roiCoords[i * 2] * invScale;
    outImageCoords[i * 2 + 1] = sy + roiCoords[i * 2 + 1] * invScale;
  }
}

/**
 * Renders the cropped square ROI from a video/image/canvas source into a
 * `destSize x destSize` canvas with constant black padding (matching GLR
 * `padding_mode: "constant"`), then extracts packed RGB `Uint8Array`.
 */
export function extractRoiRgbUint8(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
  srcWidth: number,
  srcHeight: number,
  roi: CropRoi,
  scratchCanvas: HTMLCanvasElement,
  scratchCtx: CanvasRenderingContext2D,
  outRgb: Uint8Array
): void {
  const size = roi.destSize;
  if (scratchCanvas.width !== size || scratchCanvas.height !== size) {
    scratchCanvas.width = size;
    scratchCanvas.height = size;
  }

  // Constant zero padding outside source bounds
  scratchCtx.fillStyle = '#000000';
  scratchCtx.fillRect(0, 0, size, size);

  // Intersect source ROI with [0, srcWidth] x [0, srcHeight]
  const sx0 = Math.max(0, roi.source.x);
  const sy0 = Math.max(0, roi.source.y);
  const sx1 = Math.min(srcWidth, roi.source.x + roi.source.width);
  const sy1 = Math.min(srcHeight, roi.source.y + roi.source.height);
  const sw = sx1 - sx0;
  const sh = sy1 - sy0;

  if (sw > 0 && sh > 0) {
    const dx = (sx0 - roi.source.x) * roi.scale;
    const dy = (sy0 - roi.source.y) * roi.scale;
    const dw = sw * roi.scale;
    const dh = sh * roi.scale;
    scratchCtx.drawImage(source, sx0, sy0, sw, sh, dx, dy, dw, dh);
  }

  const rgba = scratchCtx.getImageData(0, 0, size, size).data;
  const numPixels = size * size;
  for (let p = 0, s = 0, d = 0; p < numPixels; p++, s += 4, d += 3) {
    outRgb[d] = rgba[s];
    outRgb[d + 1] = rgba[s + 1];
    outRgb[d + 2] = rgba[s + 2];
  }
}

const INV_255_R = 4.366812229156494 / 255.0;
const INV_255_G = 4.464285373687744 / 255.0;
const INV_255_B = 4.44444465637207 / 255.0;
const BIAS_R = -0.48500001430511475 * 4.366812229156494;
const BIAS_G = -0.4560000002384186 * 4.464285373687744;
const BIAS_B = -0.4059999883174896 * 4.44444465637207;

/**
 * Extracts a cropped ROI directly into an ImageNet-normalized NHWC `Float32Array`
 * (`[1, destSize, destSize, 3]`) in a single pass.
 */
export function extractRoiNormalizedNhwc(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
  srcWidth: number,
  srcHeight: number,
  roi: CropRoi,
  scratchCanvas: HTMLCanvasElement,
  scratchCtx: CanvasRenderingContext2D,
  outNhwc: Float32Array,
  targetSize?: number
): void {
  const size = targetSize ?? roi.destSize;
  const drawScale = size / roi.source.width;
  if (scratchCanvas.width !== size || scratchCanvas.height !== size) {
    scratchCanvas.width = size;
    scratchCanvas.height = size;
  }

  scratchCtx.fillStyle = '#000000';
  scratchCtx.fillRect(0, 0, size, size);

  const sx0 = Math.max(0, roi.source.x);
  const sy0 = Math.max(0, roi.source.y);
  const sx1 = Math.min(srcWidth, roi.source.x + roi.source.width);
  const sy1 = Math.min(srcHeight, roi.source.y + roi.source.height);
  const sw = sx1 - sx0;
  const sh = sy1 - sy0;

  if (sw > 0 && sh > 0) {
    const dx = (sx0 - roi.source.x) * drawScale;
    const dy = (sy0 - roi.source.y) * drawScale;
    const dw = sw * drawScale;
    const dh = sh * drawScale;
    scratchCtx.drawImage(source, sx0, sy0, sw, sh, dx, dy, dw, dh);
  }

  const rgba = scratchCtx.getImageData(0, 0, size, size).data;
  const plane = size * size;
  for (let p = 0, s = 0, d = 0; p < plane; p++, s += 4, d += 3) {
    outNhwc[d] = rgba[s] * INV_255_R + BIAS_R;
    outNhwc[d + 1] = rgba[s + 1] * INV_255_G + BIAS_G;
    outNhwc[d + 2] = rgba[s + 2] * INV_255_B + BIAS_B;
  }
}

/**
 * Draws the cropped upright ROI into `scratchCanvas` without triggering a CPU `getImageData`
 * readback — used by Pure WGSL `copyExternalImageToTexture` for zero-readback GPU upload.
 */
export function drawRoiToCanvas(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
  srcWidth: number,
  srcHeight: number,
  roi: CropRoi,
  scratchCanvas: HTMLCanvasElement,
  scratchCtx: CanvasRenderingContext2D,
  targetSize?: number
): number {
  const size = targetSize ?? roi.destSize;
  const drawScale = size / roi.source.width;
  if (scratchCanvas.width !== size || scratchCanvas.height !== size) {
    scratchCanvas.width = size;
    scratchCanvas.height = size;
  }

  const sx0 = Math.max(0, roi.source.x);
  const sy0 = Math.max(0, roi.source.y);
  const sx1 = Math.min(srcWidth, roi.source.x + roi.source.width);
  const sy1 = Math.min(srcHeight, roi.source.y + roi.source.height);
  const sw = sx1 - sx0;
  const sh = sy1 - sy0;

  const needsPad =
    roi.source.x < 0 ||
    roi.source.y < 0 ||
    roi.source.x + roi.source.width > srcWidth ||
    roi.source.y + roi.source.height > srcHeight;
  if (needsPad) {
    scratchCtx.fillStyle = '#000000';
    scratchCtx.fillRect(0, 0, size, size);
  }

  if (sw > 0 && sh > 0) {
    const dx = (sx0 - roi.source.x) * drawScale;
    const dy = (sy0 - roi.source.y) * drawScale;
    const dw = sw * drawScale;
    const dh = sh * drawScale;
    scratchCtx.drawImage(source, sx0, sy0, sw, sh, dx, dy, dw, dh);
  }

  return size;
}

/**
 * Draws the cropped upright ROI into `scratchCanvas` and returns the raw
 * RGBA `Uint8ClampedArray` for ORT fallback GPU unpacking.
 */
export function extractRoiRgba(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
  srcWidth: number,
  srcHeight: number,
  roi: CropRoi,
  scratchCanvas: HTMLCanvasElement,
  scratchCtx: CanvasRenderingContext2D,
  targetSize?: number
): Uint8ClampedArray {
  const size = drawRoiToCanvas(
    source,
    srcWidth,
    srcHeight,
    roi,
    scratchCanvas,
    scratchCtx,
    targetSize
  );
  return scratchCtx.getImageData(0, 0, size, size).data;
}
