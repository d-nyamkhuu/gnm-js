/// <reference types="@webgpu/types" preserve="true" />
/**
 * `gnm-tracker/core` — Zero-Three.js headless face & OpenXR tracking SDK.
 *
 * Use this entrypoint when integrating `gnm-tracker` with Babylon.js, PlayCanvas,
 * Unity WebGL, Godot, custom WebGL/WebGPU renderers, or WebSocket streaming
 * without pulling in `three`.
 */

export {
  GnmTracker,
  openCameraStream,
  openxrWeightsToRecord,
  type CameraStreamHandle,
  type CameraStreamOptions,
  type GnmTrackerOptions,
  type InitialTrackerMode,
  type LoadProgress,
  type PredictOptions,
  type StreamHandle,
  type TrackableInput,
  type TrackerBackendInfo,
  type TrackerMode,
  type TrackingFrame,
} from './lib/gnmTracker';

export {
  OPENXR_EXPRESSION_NAMES,
  OpenXRIdx,
  OpenXRSignalPostprocessor,
  applyEyeLookConverter,
} from './gnm/openxrPostprocess';

export {
  HF_MODEL_URLS,
  evictCachedBinary,
  fetchCachedBinary,
  resolveAssetUrl,
  resolveAssetUrls,
  type FetchProgress,
  type GnmAssetUrls,
} from './inference/modelCache';
