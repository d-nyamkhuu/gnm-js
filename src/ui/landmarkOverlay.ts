import { GnmLandmarkModel } from '../gnm/gnmLandmarkModel';
import { GlrPrediction } from '../inference/glrPredictor';

/**
 * Renders GLR's 729 dense facial + tongue landmarks and 637 connectivity edges
 * accurately aligned over an `object-fit: cover` PiP video/image element.
 */
export class LandmarkOverlayRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly tongueMask: Uint8Array;
  private readonly eyeMask: Uint8Array;
  private readonly connectivity: Uint16Array;

  constructor(canvas: HTMLCanvasElement, model: GnmLandmarkModel) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Failed to create 2D context for landmark overlay');
    this.ctx = ctx;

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

  draw(pred: GlrPrediction, srcWidth: number, srcHeight: number): void {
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
}
