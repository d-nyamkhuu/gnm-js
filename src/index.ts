/// <reference types="@webgpu/types" preserve="true" />
/**
 * `gnm-tracker` — Client-Side Real-Time Facial & OpenXR 3D Avatar Tracking Library.
 *
 * High-level API:
 * - `GnmTracker`: framework-agnostic tracker accepting `<video>`, `<img>`, `<canvas>`, or `ImageBitmap`
 *   and outputting canonical 68-channel Khronos OpenXR weights, 3D head pose, eye gaze, and landmarks.
 * - `OpenXRAvatarDriver`: binds ANY Three.js rigged character (OpenXR 68, ARKit 52 / Ready Player Me,
 *   or custom morph/bone maps) directly inside your own Three.js scene.
 * - `OpenXRAvatarScene`: optional turn-key Three.js studio viewport.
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
  ARKIT_NAME_TO_OPENXR_INDEX,
  OpenXRAvatarDriver,
  mirrorOpenXrWeights,
  type AvatarBindStats,
  type AvatarBoneOverrides,
  type AvatarDriverOptions,
} from './lib/openxrAvatarDriver';

export { OpenXRAvatarScene, type AvatarPoseInput } from './avatar/openxrAvatarScene';

export {
  OPENXR_EXPRESSION_NAMES,
  OpenXRIdx,
  OpenXRSignalPostprocessor,
  applyEyeLookConverter,
} from './gnm/openxrPostprocess';

// Low-level building blocks for custom pipelines & integrations
export { GnmLandmarkFitter, type FitResult, type FitterConfig } from './gnm/gnmFitter';
export { type GnmLandmarkModel, loadGnmLandmarkModel } from './gnm/gnmLandmarkModel';
export { GlrPredictor, type GlrCreateOptions, type GlrPrediction } from './inference/glrPredictor';
export {
  MediaPipeTurboTracker,
  type MediaPipePrediction,
  type MediaPipeRunOptions,
} from './inference/mediapipeTracker';
export { OpenXRExpressionMapper } from './inference/openxrMapper';
export {
  HF_MODEL_URLS,
  evictCachedBinary,
  fetchCachedBinary,
  resolveAssetUrl,
  resolveAssetUrls,
  type FetchProgress,
  type GnmAssetUrls,
} from './inference/modelCache';
export { LandmarkOverlayRenderer } from './ui/landmarkOverlay';
