import { GnmLandmarkModel } from '../gnm/gnmLandmarkModel';
import type { GlrPrediction } from '../inference/glrPredictor';

const MEDIAPIPE_CONTOUR_POLYLINES: readonly (readonly number[])[] = [
  [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
  ],
  [276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
  [46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
  [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263],
  [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
  [168, 6, 197, 195, 5, 4, 1, 19, 94, 2],
  [98, 97, 2, 326, 327],
  [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61],
  [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78],
];

const MEDIAPIPE_IRIS_INDICES: readonly number[] = [
  468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
];

/**
 * Renders GLR's 729 dense facial + tongue landmarks and 637 connectivity edges
 * accurately aligned over an `object-fit: cover` PiP video/image element.
 */
export class LandmarkOverlayRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private tongueMask: Uint8Array = new Uint8Array(0);
  private eyeMask: Uint8Array = new Uint8Array(0);
  private connectivity: Uint16Array = new Uint16Array(0);

  constructor(canvas: HTMLCanvasElement, model?: GnmLandmarkModel | null) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Failed to create 2D context for landmark overlay');
    this.ctx = ctx;

    if (model) {
      this.setGnmModel(model);
    }
  }

  setGnmModel(model: GnmLandmarkModel): void {
    this.connectivity = model.connectivity;
    this.tongueMask = new Uint8Array(model.numLandmarks);
    for (const idx of model.meta.landmarkGroups.tongue) this.tongueMask[idx] = 1;

    this.eyeMask = new Uint8Array(model.numLandmarks);
    for (const idx of model.meta.landmarkGroups.leftEye) this.eyeMask[idx] = 1;
    for (const idx of model.meta.landmarkGroups.rightEye) this.eyeMask[idx] = 1;
  }

  clear(): void {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  draw(
    pred: Pick<GlrPrediction, 'valid' | 'imageCoords' | 'normalizedSigmas'>,
    srcWidth: number,
    srcHeight: number
  ): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const dispW = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const dispH = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== dispW || this.canvas.height !== dispH) {
      this.canvas.width = dispW;
      this.canvas.height = dispH;
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, dispW, dispH);
    if (!pred.valid || srcWidth <= 0 || srcHeight <= 0) return;

    // Match CSS `object-fit: cover` mapping from source image pixels -> canvas pixels
    const scale = Math.max(dispW / srcWidth, dispH / srcHeight);
    const offsetX = (dispW - srcWidth * scale) * 0.5;
    const offsetY = (dispH - srcHeight * scale) * 0.5;

    const coords = pred.imageCoords;
    const normSigmas = pred.normalizedSigmas;

    // 1. Draw 637 wireframe connectivity edges
    ctx.lineWidth = Math.max(0.8, 0.85 * dpr);
    ctx.strokeStyle = 'rgba(228, 192, 135, 0.42)';
    ctx.beginPath();
    for (let e = 0; e < this.connectivity.length; e += 2) {
      const a = this.connectivity[e];
      const b = this.connectivity[e + 1];
      if (this.tongueMask[a] || this.tongueMask[b]) continue;
      if (normSigmas[a] > 0.06 || normSigmas[b] > 0.06) continue;
      ctx.moveTo(coords[a * 2] * scale + offsetX, coords[a * 2 + 1] * scale + offsetY);
      ctx.lineTo(coords[b * 2] * scale + offsetX, coords[b * 2 + 1] * scale + offsetY);
    }
    ctx.stroke();

    // 2. Draw confident tongue wireframe in warm coral
    ctx.strokeStyle = 'rgba(235, 118, 112, 0.72)';
    ctx.beginPath();
    for (let e = 0; e < this.connectivity.length; e += 2) {
      const a = this.connectivity[e];
      const b = this.connectivity[e + 1];
      if (!this.tongueMask[a] && !this.tongueMask[b]) continue;
      if (normSigmas[a] > 0.032 || normSigmas[b] > 0.032) continue;
      ctx.moveTo(coords[a * 2] * scale + offsetX, coords[a * 2 + 1] * scale + offsetY);
      ctx.lineTo(coords[b * 2] * scale + offsetX, coords[b * 2 + 1] * scale + offsetY);
    }
    ctx.stroke();

    // 3. Highlight the 16 iris/eyeball landmarks
    const dotR = Math.max(1.2, 1.35 * dpr);
    ctx.fillStyle = 'rgba(126, 224, 212, 0.92)';
    ctx.beginPath();
    for (let i = 0; i < this.eyeMask.length; i++) {
      if (!this.eyeMask[i] || normSigmas[i] > 0.05) continue;
      const x = coords[i * 2] * scale + offsetX;
      const y = coords[i * 2 + 1] * scale + offsetY;
      ctx.moveTo(x + dotR, y);
      ctx.arc(x, y, dotR, 0, Math.PI * 2);
    }
    ctx.fill();
  }

  /** Renders MediaPipe Turbo 478-landmark contours and irises aligned over `object-fit: cover` PiP. */
  drawMediaPipeLandmarks(
    coords: Float32Array,
    landmarkCount: number,
    srcWidth: number,
    srcHeight: number
  ): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const dispW = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const dispH = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== dispW || this.canvas.height !== dispH) {
      this.canvas.width = dispW;
      this.canvas.height = dispH;
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, dispW, dispH);
    if (landmarkCount <= 0 || srcWidth <= 0 || srcHeight <= 0) return;

    const scale = Math.max(dispW / srcWidth, dispH / srcHeight);
    const offsetX = (dispW - srcWidth * scale) * 0.5;
    const offsetY = (dispH - srcHeight * scale) * 0.5;

    ctx.lineWidth = Math.max(0.85, 0.9 * dpr);
    ctx.strokeStyle = 'rgba(228, 192, 135, 0.58)';
    ctx.beginPath();
    for (let p = 0; p < MEDIAPIPE_CONTOUR_POLYLINES.length; p++) {
      const poly = MEDIAPIPE_CONTOUR_POLYLINES[p];
      let started = false;
      for (let i = 0; i < poly.length; i++) {
        const idx = poly[i];
        if (idx >= landmarkCount) continue;
        const x = coords[idx * 2] * scale + offsetX;
        const y = coords[idx * 2 + 1] * scale + offsetY;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
    }
    ctx.stroke();

    const dotR = Math.max(1.3, 1.45 * dpr);
    ctx.fillStyle = 'rgba(126, 224, 212, 0.95)';
    ctx.beginPath();
    for (let i = 0; i < MEDIAPIPE_IRIS_INDICES.length; i++) {
      const idx = MEDIAPIPE_IRIS_INDICES[i];
      if (idx >= landmarkCount) continue;
      const x = coords[idx * 2] * scale + offsetX;
      const y = coords[idx * 2 + 1] * scale + offsetY;
      ctx.moveTo(x + dotR, y);
      ctx.arc(x, y, dotR, 0, Math.PI * 2);
    }
    ctx.fill();
  }
}
