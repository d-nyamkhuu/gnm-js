/**
 * Runtime regression tests for the SDK. They use the real fitter, driver and tracker with fake
 * engines, so they need no browser, GPU or camera.
 */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import * as THREE from 'three';
import { createServer } from 'vite';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const near = (actual, expected, tolerance, label) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} is not ${expected}`);

// --- Minimal browser stand-ins ---
class FakeVideo {
  videoWidth = 640;
  videoHeight = 480;
  readyState = 4;
  callbacks = [];
  requestVideoFrameCallback(cb) {
    return this.callbacks.push(cb);
  }
  tick() {
    for (const cb of this.callbacks.splice(0)) cb();
  }
  async play() {}
  pause() {}
}
class FakeImage {
  naturalWidth = 640;
  naturalHeight = 480;
}
Object.assign(globalThis, {
  HTMLVideoElement: FakeVideo,
  HTMLImageElement: FakeImage,
  HTMLCanvasElement: class {},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
});

const vite = await createServer({
  configFile: false,
  logLevel: 'error',
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
const load = (file) => vite.ssrLoadModule(`/src/${file}`);
const { GnmTracker, openCameraStream } = await load('lib/gnmTracker.ts');
const { GnmLandmarkFitter } = await load('gnm/gnmFitter.ts');
const { loadGnmLandmarkModel } = await load('gnm/gnmLandmarkModel.ts');
const { rotVecToMat3 } = await load('gnm/math3d.ts');
const { MediaPipeTurboTracker } = await load('inference/mediapipeTracker.ts');
const { fetchCachedBinary } = await load('inference/modelCache.ts');
const { OpenXRAvatarDriver } = await load('lib/openxrAvatarDriver.ts');
await vite.close();

globalThis.fetch = async (url) => new Response(await readFile(url));
const model = await loadGnmLandmarkModel('public/data');

// --- Synthetic faces ---
const W = 640;
const H = 480;

/** Deterministic normal-ish values, so failures are reproducible. */
function noise(seed, count, scale) {
  let state = seed;
  const next = () => ((state = (state * 16807) % 2147483647) / 2147483647) * 2 - 1;
  return Array.from({ length: count }, () => (next() + next() + next()) * scale);
}

/** Projects a GNM head with the camera model that the fitter assumes. */
function project({ identity = [], expression = [], yaw = 0 }) {
  const n = model.numLandmarks;
  const verts = model.templateVertices.slice(0, n * 3);
  const add = (basis, weights) =>
    weights.forEach((w, k) => {
      for (let i = 0; i < n * 3; i++) verts[i] += w * basis[k * n * 3 + i];
    });
  add(model.identityBasis, identity);
  add(model.expressionBasis, expression);

  const R = new Float32Array(9);
  rotVecToMat3(0, yaw, 0, R);
  const pivot = model.templateJoints.slice(3, 6);
  const f = 1.15 * Math.max(W, H);
  const out = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    const v = [0, 1, 2].map((a) => verts[i * 3 + a] - pivot[a]);
    const [x, y, z] = [0, 3, 6].map((r) => R[r] * v[0] + R[r + 1] * v[1] + R[r + 2] * v[2]);
    out[i * 2] = W / 2 + (f * x) / (0.65 - z);
    out[i * 2 + 1] = H / 2 - (f * y) / (0.65 - z);
  }
  return out;
}
const personA = { identity: noise(11, model.kIdentity, 1.0) };
const personB = { identity: noise(97, model.kIdentity, 1.0) };
const smile = noise(5, model.kExpression, 0.3);
const sigmas = new Float32Array(model.numLandmarks).fill(1);

/** A GNM tracker whose network is replaced by the landmarks in `state.landmarks`. */
function gnmTracker(state = {}) {
  const tracker = new GnmTracker('gnm', {});
  let frame = 0;
  tracker.glr = {
    accelerator: 'webgpu',
    disposed: false,
    async predictFrame() {
      await sleep(state.delay ?? 0);
      if (state.error) throw state.error;
      return {
        valid: !state.lost,
        imageCoords: state.landmarks ?? project(personA),
        imageSigmas: sigmas,
        normalizedSigmas: sigmas,
        inferenceMs: 1,
        medianNormalizedSigma: 0.01,
      };
    },
    resetTracking() {},
    async dispose() {
      this.disposed = true;
    },
  };
  tracker.gnmModel = model;
  tracker.fitter = new GnmLandmarkFitter(model);
  tracker.mapper = {
    async map(pca) {
      state.pca = pca.slice();
      return { weights: new Float32Array(68).fill(++frame / 100), mapMs: 0 };
    },
  };
  return tracker;
}

// --- Tracker lifecycle ---
test('disposing during a frame lets it finish and rejects later frames', async () => {
  const tracker = gnmTracker({ delay: 20 });
  const { glr } = tracker;
  const inProgress = tracker.predict(new FakeVideo());
  await sleep(2);
  await tracker.dispose();
  assert.equal((await inProgress).valid, true);
  assert.equal(glr.disposed, true);
  await assert.rejects(tracker.predict(new FakeVideo()), /disposed/);
});

test('disposing stops streams', async () => {
  const tracker = gnmTracker();
  const video = new FakeVideo();
  const stream = tracker.startStream(video, () => {});
  video.tick();
  await sleep(5);
  await tracker.dispose();
  video.tick();
  assert.equal(stream.active, false);
  assert.equal(video.callbacks.length, 0);
});

test('an engine that finishes loading after dispose is released', async () => {
  const tracker = gnmTracker();
  const late = tracker.glr;
  tracker.glr = null;
  let finish;
  tracker.createGlr = () => new Promise((resolve) => (finish = () => resolve(late)));
  const loading = tracker.setMode('gnm');
  await sleep(2);
  await tracker.dispose();
  finish();
  await assert.rejects(loading, /disposed/);
  assert.equal(late.disposed, true);
  assert.equal(tracker.glr, null);
});

test('returned frames are not overwritten by later ones', async () => {
  const tracker = gnmTracker();
  const first = await tracker.predict(new FakeVideo());
  const copy = structuredClone(first);
  await tracker.predict(new FakeVideo());
  assert.deepEqual(first, copy);
});

test('a lost GPU is replaced by a new device, then by WASM', async () => {
  const state = { error: new Error('device lost') };
  const tracker = gnmTracker(state);
  const requested = [];
  const reasons = [];
  tracker.onBackendChange = (_info, reason) => reasons.push(reason);
  tracker.createGlr = async (preferWebGpu) => {
    requested.push(preferWebGpu);
    // The first replacement breaks as well.
    const next = gnmTracker(preferWebGpu ? { error: new Error('lost again') } : {}).glr;
    next.accelerator = preferWebGpu ? 'webgpu' : 'wasm';
    return next;
  };
  const failed = tracker.glr;
  await assert.rejects(tracker.predict(new FakeVideo()), /lost again/);
  assert.equal(failed.disposed, true);
  assert.equal((await tracker.predict(new FakeVideo())).valid, true);
  assert.deepEqual(requested, [true, false]);
  assert.deepEqual(reasons, ['device lost', 'lost again']);
});

test('a failed backend switch keeps the working engine', async () => {
  const tracker = gnmTracker();
  const { glr } = tracker;
  tracker.createGlr = async () => {
    throw new Error('no backend');
  };
  await assert.rejects(tracker.setPreferWebGpu(false), /no backend/);
  assert.equal(tracker.glr, glr);
  assert.equal((await tracker.predict(new FakeVideo())).valid, true);
});

// --- Photos and people ---
test('photos do not influence each other', async () => {
  const state = {};
  const tracker = gnmTracker(state);
  const photo = async (person) => {
    state.landmarks = project({ ...person, expression: smile });
    const frame = await tracker.predict(new FakeImage(), { staticImage: true });
    return { pca: state.pca, head: frame.headRotVec };
  };
  const alone = await photo(personB);
  for (let i = 0; i < 3; i++) await photo(personA);
  assert.deepEqual(await photo(personB), alone);
});

test('Zero Pose applies to later photos', async () => {
  const state = { landmarks: project({ ...personA, yaw: 0.3 }) };
  const tracker = gnmTracker(state);
  const yaw = async () =>
    (await tracker.predict(new FakeImage(), { staticImage: true })).headRotVec[1];
  near(await yaw(), 0.3, 0.03, 'measured yaw');
  tracker.calibrateNeutral();
  near(await yaw(), 0, 0.001, 'yaw after Zero Pose');
  tracker.reset();
  near(await yaw(), 0.3, 0.03, 'yaw after reset');
});

test('the face shape is recalibrated for a new person, but not for an expression', () => {
  const fitter = new GnmLandmarkFitter(model);
  const config = { calibrateIdentity: true, temporalSmoothness: 0.35, expressionGain: 1 };
  let resets = 0;
  const reset = fitter.reset.bind(fitter);
  fitter.reset = (options) => {
    resets++;
    reset(options);
  };
  const run = (face, frames) => {
    const landmarks = project(face);
    let error = 0;
    for (let i = 0; i < frames; i++) {
      const fit = fitter.fit(landmarks, sigmas, W, H, config);
      assert.ok(fit.translation[2] > 0.2, 'a frame must not contain a reset pose');
      error = fit.reprojectionErrorPx;
    }
    return error;
  };
  const own = run(personA, 120);
  run({ ...personA, expression: smile }, 90);
  run({ ...personA, yaw: 0.4 }, 90);
  assert.equal(resets, 0);
  const other = run(personB, 200);
  assert.equal(resets, 1);
  assert.ok(other < own * 2, `new person fits at ${other} px, the first at ${own} px`);
});

// --- Turbo mode ---
const mediaPipeResult = (scores) => ({
  faceLandmarks: [Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }))],
  faceBlendshapes: [
    { categories: Object.entries(scores).map(([categoryName, score]) => ({ categoryName, score })) },
  ],
  facialTransformationMatrixes: [{ data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -40, 1] }],
});

test('Turbo Zero Pose can be pressed repeatedly', () => {
  const landmarker = {
    detectForVideo: () => mediaPipeResult({ eyeLookOutLeft: 0.6, eyeLookInRight: 0.6 }),
  };
  const turbo = new MediaPipeTurboTracker(landmarker, 'CPU');
  const gaze = () =>
    turbo.predictFrame({}, W, H, { expressionGain: 1, smoothingAlpha: 0 }).leftEyeRotVec[1];
  assert.ok(gaze() > 0.2);
  for (let press = 0; press < 3; press++) {
    turbo.calibrateNeutralPose();
    assert.equal(gaze(), 0);
  }
});

test('Turbo treats photos as independent images and reports engine errors', async () => {
  const calls = [];
  const landmarker = {
    setOptions: async ({ runningMode }) => calls.push(runningMode),
    detect: () => (calls.push('detect'), mediaPipeResult({ jawOpen: 1 })),
    detectForVideo: () => {
      throw new Error('graph failed');
    },
  };
  const tracker = new GnmTracker('turbo', {});
  tracker.mpTracker = new MediaPipeTurboTracker(landmarker, 'CPU');
  await tracker.predict(new FakeImage(), { staticImage: true });
  await assert.rejects(tracker.predict(new FakeVideo()), /graph failed/);
  assert.deepEqual(calls, ['IMAGE', 'detect', 'VIDEO']);
});

// --- Avatar driver ---
function rig(names, setup = () => {}) {
  const root = new THREE.Group();
  const bones = names.map((name) => Object.assign(new THREE.Bone(), { name }));
  bones.reduce((parent, bone) => (parent.add(bone), bone), root);
  setup(bones);
  // The host scene may turn the whole avatar. That must not change the pose inside it.
  root.rotation.set(0.2, 1, 0);
  root.updateMatrixWorld(true);
  return { root, bones };
}

/** Rotation of `bone` from its rest pose, as axis * degrees in the avatar's own axes. */
function headTurn({ root, bones }, rotVec) {
  const bone = bones.at(-1);
  const inRoot = () =>
    root.getWorldQuaternion(new THREE.Quaternion()).invert()
      .multiply(bone.getWorldQuaternion(new THREE.Quaternion()));
  const rest = inRoot();
  new OpenXRAvatarDriver(root, { mirror: false }).applyFrame(
    {
      valid: true,
      openxrWeights: new Float32Array(68),
      headRotVec: new Float32Array(rotVec),
      leftEyeRotVec: new Float32Array(3),
      rightEyeRotVec: new Float32Array(3),
    },
    true
  );
  root.updateMatrixWorld(true);
  const q = inRoot().multiply(rest.invert());
  const degrees = THREE.MathUtils.radToDeg(2 * Math.acos(Math.min(1, q.w)));
  return new THREE.Vector3(q.x, q.y, q.z).normalize().multiplyScalar(degrees);
}

test('the head turns fully and around the right axis on any rig', () => {
  const twist = (bones) => bones.forEach((b, i) => b.rotation.set(1.2 - i, 0.4, i * 0.7));
  const rigs = {
    bundled: rig(['cn_neckBase_jnt', 'cn_neckMid_jnt', 'cn_head_jnt']),
    mixamo: rig(['mixamorigNeck', 'mixamorigHead']),
    'head only': rig(['Head']),
    'rotated rest pose': rig(['Armature', 'Neck', 'Head'], twist),
  };
  for (const [name, r] of Object.entries(rigs)) {
    const turn = headTurn(r, [0, Math.PI / 6, 0]);
    near(turn.x, 0, 0.01, `${name} pitch`);
    near(turn.y, 30, 0.01, `${name} yaw`);
    near(turn.z, 0, 0.01, `${name} roll`);
  }
});

test('bones are found by whole words', () => {
  const found = (names, meshName) => {
    const { root } = rig(names);
    if (meshName) root.children.unshift(Object.assign(new THREE.Mesh(), { name: meshName }));
    return new OpenXRAvatarDriver(root).boneSlots.map((slot) => slot?.bone.name ?? null);
  };
  assert.deepEqual(
    found(['Hips', 'Neck', 'Head', 'HeadTop_End', 'LeftEyebrow', 'LeftEye', 'RightEye'], 'Wolf3D_Head'),
    [null, 'Neck', 'Head', 'LeftEye', 'RightEye']
  );
  assert.deepEqual(
    found(['CC_Base_NeckTwist01', 'CC_Base_NeckTwist02', 'CC_Base_Head', 'CC_Base_L_Eye', 'CC_Base_R_Eye']),
    ['CC_Base_NeckTwist01', 'CC_Base_NeckTwist02', 'CC_Base_Head', 'CC_Base_L_Eye', 'CC_Base_R_Eye']
  );
  assert.deepEqual(
    found(['neck_01', 'neck_02', 'head', 'lefteye', 'eyeball_r', 'eye_target_l']),
    ['neck_01', 'neck_02', 'head', 'lefteye', 'eyeball_r']
  );
});

// --- Downloads and camera ---
test('unusable model downloads are rejected and not cached', async () => {
  const store = new Map([['https://x/old.bin', new Response('<!DOCTYPE html>')]]);
  globalThis.caches = {
    keys: async () => [],
    open: async () => ({
      match: async (url) => store.get(url)?.clone(),
      put: async (url, response) => void store.set(url, response),
      delete: async (url) => store.delete(url),
    }),
  };
  let body = '<!DOCTYPE html>';
  let headers = {};
  globalThis.fetch = async () => new Response(body, { headers });
  await assert.rejects(fetchCachedBinary('https://x/m.bin'), /HTML page/);
  body = new Uint8Array([1, 2, 3]);
  headers = { 'content-length': '5' };
  await assert.rejects(fetchCachedBinary('https://x/m.bin'), /truncated/);
  headers = {};
  assert.deepEqual([...(await fetchCachedBinary('https://x/m.bin'))], [1, 2, 3]);
  // An HTML page that an earlier version cached is replaced.
  assert.deepEqual([...(await fetchCachedBinary('https://x/old.bin'))], [1, 2, 3]);
});

test('aborting during the permission prompt releases the camera', async () => {
  const track = { live: true, stop: () => (track.live = false) };
  let grant;
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      mediaDevices: { getUserMedia: () => new Promise((resolve) => (grant = resolve)) },
    },
  });
  const abort = new AbortController();
  const opening = openCameraStream(new FakeVideo(), { signal: abort.signal });
  abort.abort();
  grant({ getTracks: () => [track] });
  await assert.rejects(opening, { name: 'AbortError' });
  assert.equal(track.live, false);
});
