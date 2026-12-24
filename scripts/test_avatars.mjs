import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { createServer } from 'vite';

// Load the same TypeScript as the demo without a browser or a network server.
const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
const { OpenXRAvatarDriver } = await vite.ssrLoadModule('/src/lib/openxrAvatarDriver.ts');
const { OPENXR_EXPRESSION_NAMES: names, applyEyeLookConverter, OpenXRSignalPostprocessor } =
  await vite.ssrLoadModule('/src/gnm/openxrPostprocess.ts');
await vite.close();

const meta = JSON.parse(await readFile('public/data/gnm_v4_landmarks.json', 'utf8'));
assert.equal(names.length, 68);
assert.deepEqual(names.map(n => n.toLowerCase()), meta.openxrNames.map(n => n.replaceAll('_', '')));

// Sparse samples from a low-FPS stream. Reject one bad reading, but retain
// a brief tongue gesture like the one in clip_01 at 3.65–4.65 seconds.
const post = new OpenXRSignalPostprocessor();
const zero = new Float32Array(3);
function trackTongue(weight) {
  const raw = new Float32Array(68);
  raw[63] = weight;
  return post.process(raw, zero, zero, { enabled: true, smoothingAlpha: 0 })[63];
}
for (const value of [0, 0, 0.8, 0, 0, 0, 0, 0, 0, 0.65]) assert.equal(trackTongue(value), 0);
assert.ok(trackTongue(0.68) > 0.5);
assert.ok(trackTongue(0.79) > 0.5);
trackTongue(0);
assert.equal(trackTongue(0), 0);

// Expected pairs in GNM order. Horizontal gaze swaps both eye and direction.
const pairs = [
  [0, 1], [2, 3], [4, 5], [6, 7], [10, 11], [12, 13], [14, 15],
  [16, 19], [17, 18], [20, 21], [22, 23], [25, 26], [28, 29], [30, 31],
  [32, 33], [34, 36], [35, 37], [38, 39], [40, 41], [42, 43], [44, 46],
  [45, 47], [48, 49], [51, 52], [53, 54], [55, 56], [57, 58], [59, 60],
  [61, 62], [64, 65],
];
const mirrored = names.map((_, i) => i);
for (const [a, b] of pairs) [mirrored[a], mirrored[b]] = [b, a];

// Skip just the PNG decode. Three still expands the actual sparse GLB targets.
const loader = new GLTFLoader().register(() => ({
  name: 'skipTextureDecode',
  loadTexture: async () => null,
}));
for (const file of ['avatar1', 'avatar2', 'avatar3', 'avatar4', 'santa-cartoon', 'santa']) {
  const bytes = await readFile('public/avatars/' + file + '.glb');
  const { scene } = await loader.parseAsync(Uint8Array.from(bytes).buffer, '');
  const driver = new OpenXRAvatarDriver(scene);
  assert.equal(driver.stats.matchedBones, 5);
  assert.equal(driver.stats.matchedMorphs, 68);
  const meshes = [];
  scene.traverse(obj => {
    if (obj.morphTargetDictionary) meshes.push(obj);
  });
  assert.ok(meshes.length > 0);
  const eyes = ['lf_eye_jnt', 'rt_eye_jnt'].map(n => scene.getObjectByName(n));
  const frame = {
    valid: true, openxrWeights: new Float32Array(68), headRotVec: new Float32Array(3),
    leftEyeRotVec: new Float32Array(3), rightEyeRotVec: new Float32Array(3),
  };
  for (const mesh of meshes) {
    assert.deepEqual(Object.keys(mesh.morphTargetDictionary), names);
  }
  for (let i = 0; i < names.length; i++) {
    let peak = 0;
    for (const mesh of meshes) {
      const delta = mesh.geometry.morphAttributes.position[i].array;
      for (const value of delta) peak = Math.max(peak, Math.abs(value));
    }
    assert.ok(Number.isFinite(peak) && peak > 0.0001, names[i] + ' missing usable motion');
    frame.openxrWeights.fill(0);
    frame.openxrWeights[i] = 1;
    for (const mirror of [false, true]) {
      driver.setMirror(mirror);
      driver.applyFrame(frame, true);
      const expected = mirror ? mirrored[i] : i;
      for (const mesh of meshes) {
        assert.ok(mesh.morphTargetInfluences.every((v, k) => v === +(k === expected)), names[i]);
      }
      if (expected >= 14 && expected <= 21) {
        const side = expected % 2;
        const q = eyes[side].quaternion;
        const signed = [q.x, q.y, -q.y, -q.x][Math.floor((expected - 14) / 2)];
        assert.ok(signed > 0, names[expected]);
        assert.equal(eyes[1 - side].quaternion.w, 1);
      }
    }
  }
  // A real eye measurement and its derived weights must not rotate the eye twice.
  frame.openxrWeights.fill(0);
  frame.leftEyeRotVec[1] = 0.2;
  applyEyeLookConverter(frame.openxrWeights, frame.leftEyeRotVec, frame.rightEyeRotVec);
  driver.setMirror(true);
  driver.applyFrame(frame, true);
  assert.ok(Math.abs(eyes[1].quaternion.y + Math.sin(0.1)) < 1e-6);
  // Combined GNM outputs should not overdrive the lids or leave the lips
  // separated on a closed consonant. These corrections are render-only.
  driver.setMirror(false);
  frame.openxrWeights[12] = 1;
  frame.openxrWeights[28] = 0.6;
  frame.openxrWeights[59] = 0.3;
  frame.openxrWeights[24] = 0.4;
  frame.openxrWeights[50] = 1;
  const original = frame.openxrWeights.slice();
  driver.applyFrame(frame, true);
  assert.deepEqual(frame.openxrWeights, original);
  for (const mesh of meshes) {
    assert.equal(mesh.morphTargetInfluences[12], 1);
    for (const i of [16, 24, 28, 59]) assert.equal(mesh.morphTargetInfluences[i], 0);
  }
  driver.resetPose();
  assert.ok(meshes.every(m => m.morphTargetInfluences.every(v => v === 0)));
  console.log(scene.userData.character, 'passed 68 direct and 68 mirrored channels');
}
