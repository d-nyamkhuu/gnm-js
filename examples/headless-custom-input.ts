/**
 * Example 2: Headless zero-Three.js usage (`gnm-tracker/core`) with custom inputs
 * (static <img>, <canvas>, WebRTC <video>, or ImageBitmap) for Babylon.js,
 * PlayCanvas, React Three Fiber, or WebSocket/WebRTC avatar streaming.
 */
import { GnmTracker, OpenXRIdx, openxrWeightsToRecord, type TrackableInput } from '../src/core';

export async function trackAnyInputHeadless(input: TrackableInput, isStaticPhoto = false) {
  // Zero Three.js imported! Works with any renderer or streaming protocol.
  const tracker = await GnmTracker.create({
    mode: 'turbo', // or 'gnm' for 729-pt + 5 tongue channels, or 'auto'
    assetsBaseUrl: 'https://d-nyamkhuu.github.io/gnm-tracker/',
  });

  // Single-frame inference on ANY <img>, <video>, <canvas>, or ImageBitmap:
  const frame = await tracker.predict(input, { staticImage: isStaticPhoto });

  if (frame.valid) {
    // Option A: Zero-allocation Float32Array indexing (fastest for 60 FPS loops)
    const jawDrop = frame.openxrWeights[OpenXRIdx.JAW_DROP];
    const blinkL = frame.openxrWeights[OpenXRIdx.EYES_CLOSED_L];
    const [headRx, headRy, headRz] = frame.headRotVec;

    // Option B: Plain `{ JawDrop: 0.42, LipCornerPullerL: 0.71, ... }` JSON object
    const namedWeights = openxrWeightsToRecord(frame.openxrWeights);

    console.log({
      mode: frame.mode,
      jawDrop,
      blinkL,
      headRotRad: [headRx, headRy, headRz],
      landmarks: frame.landmarkCount,
      latencyMs: frame.metrics.totalMs.toFixed(1),
      namedWeights,
    });
  }

  // Hot-swap engines at runtime without recreating the tracker:
  // await tracker.setMode('gnm');

  await tracker.dispose();
  return frame;
}
