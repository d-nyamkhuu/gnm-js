/**
 * Adaptive thermal & duty-cycle governor for sustained real-time WebGPU
 * tracking on mobile devices (especially iOS Safari on Apple Silicon).
 *
 * Running back-to-back WebGPU dispatches at ~95–100% duty cycle triggers iOS's
 * QoS/thermal demotion from Performance cores to Efficiency cores after ~35–40s
 * (a sudden ~3× slowdown from 30 FPS down to 10 FPS). Keeping steady-state GPU
 * duty cycle near ~58% (~20–24 FPS GLR + 60 FPS interpolated avatar rendering)
 * gives Apple's GPU/CPU ~16–20 ms of idle headroom every frame so performance
 * stays flat indefinitely.
 */
export class ThermalGovernor {
  private readonly isMobile: boolean;
  private enabled: boolean;

  private sampleCount = 0;
  private coldBaselineMs = 28;
  private emaGlrMs = 28;
  private lastDelayMs = 0;
  private state: 'off' | 'burst' | 'paced' | 'cooling' = 'off';

  constructor(isMobile: boolean, enabled = true) {
    this.isMobile = isMobile;
    this.enabled = enabled;
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.lastDelayMs = 0;
      this.state = 'off';
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  reset(): void {
    this.sampleCount = 0;
    this.coldBaselineMs = 28;
    this.emaGlrMs = 28;
    this.lastDelayMs = 0;
    this.state = this.enabled && this.isMobile ? 'paced' : 'off';
  }

  /**
   * Records a completed inference frame and returns the recommended cooldown
   * delay (ms) before launching the next WebGPU inference frame.
   */
  recordFrame(glrMs: number, totalFrameMs: number): number {
    if (!this.enabled || !this.isMobile || !Number.isFinite(glrMs) || glrMs <= 0) {
      this.lastDelayMs = 0;
      this.state = 'off';
      return 0;
    }

    // Ignore extreme tab-background pauses (> 400 ms) so they don't pollute EMA
    if (glrMs > 400) {
      this.lastDelayMs = 0;
      return 0;
    }

    this.sampleCount++;
    if (this.sampleCount === 1) {
      this.coldBaselineMs = Math.max(14, Math.min(42, glrMs));
      this.emaGlrMs = glrMs;
    } else {
      // Track the fast cold baseline during the opening ~15 frames (or whenever faster)
      if (this.sampleCount <= 15 || glrMs < this.coldBaselineMs) {
        this.coldBaselineMs = Math.max(14, Math.min(this.coldBaselineMs, glrMs));
      }
      this.emaGlrMs = this.emaGlrMs * 0.82 + glrMs * 0.18;
    }

    // Gentle ~24 FPS ceiling (41.5 ms interval) to give mobile GPU ~10-12 ms
    // of breathing room while cool, without EVER adding extra sleep delay if
    // iOS has already slowed inference past 41.5 ms (so warm FPS is never crushed).
    const targetIntervalMs = 41.5;
    const delayMs = Math.max(0, targetIntervalMs - totalFrameMs);
    const driftRatio = this.emaGlrMs / Math.max(12, this.coldBaselineMs);
    this.state = driftRatio > 1.35 ? 'cooling' : 'paced';
    this.lastDelayMs = delayMs;
    return delayMs;
  }

  getStatusSummary(): {
    state: string;
    coldBaselineMs: number;
    emaGlrMs: number;
    lastDelayMs: number;
  } {
    return {
      state: this.state,
      coldBaselineMs: Number(this.coldBaselineMs.toFixed(1)),
      emaGlrMs: Number(this.emaGlrMs.toFixed(1)),
      lastDelayMs: Number(this.lastDelayMs.toFixed(1)),
    };
  }
}
