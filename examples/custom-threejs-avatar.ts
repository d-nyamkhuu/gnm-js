/**
 * Example 1: Bring your own Three.js scene + ANY custom 3D `.glb` character
 * (Khronos OpenXR 68, Apple ARKit 52, Ready Player Me, Mixamo, or custom rig).
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { GnmTracker, OpenXRAvatarDriver, openCameraStream } from '../src';

export async function runCustomThreeJsAvatar(
  canvas: HTMLCanvasElement,
  videoEl: HTMLVideoElement,
  avatarGlbUrl: string
) {
  // 1. Your own Three.js scene, camera, lights, and renderer
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, canvas.clientWidth / canvas.clientHeight, 0.05, 20);
  camera.position.set(0, 1.5, 0.9);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  scene.add(new THREE.HemisphereLight(0xffffff, 0x333344, 1.3));
  const key = new THREE.DirectionalLight(0xffffff, 1.5);
  key.position.set(1, 2, 2);
  scene.add(key);

  // 2. Load ANY rigged .glb avatar (OpenXR 68 OR ARKit 52 / Ready Player Me!)
  const gltf = await new GLTFLoader().loadAsync(avatarGlbUrl);
  scene.add(gltf.scene);

  const driver = new OpenXRAvatarDriver(gltf.scene, {
    mirror: true,
    arkitAutoMap: true, // Automatically binds ARKit 52 names like jawOpen, mouthSmileLeft, eyeBlinkLeft
    // Optional overrides for non-standard rigs:
    // bones: { head: 'MyHeadBone', leftEye: 'Eye_L', rightEye: 'Eye_R' },
    // blendshapeMap: { CustomSmileL: 'LipCornerPullerL', CustomMouthOpen: 'JawDrop' },
  });
  console.log('Bound avatar:', driver.stats);

  // 3. Initialize GnmTracker (auto-picks GNM HQ Pure WGSL or MediaPipe Turbo 60)
  const tracker = await GnmTracker.create({
    mode: 'auto', // 'auto' | 'gnm' | 'turbo'
    assetsBaseUrl: 'https://d-nyamkhuu.github.io/gnm-tracker/', // or your own hosted './' path
  });

  // 4. Open webcam (or pass any <video> / <canvas> / <img> element!)
  const cam = await openCameraStream(videoEl, { facingMode: 'user', frameRate: 60 });
  const stream = tracker.startStream(videoEl, (frame) => {
    driver.applyFrame(frame);
  });

  // 5. Standard Three.js render loop
  let last = performance.now();
  let raf = 0;
  const render = (now: number) => {
    raf = requestAnimationFrame(render);
    driver.update((now - last) / 1000);
    last = now;
    renderer.render(scene, camera);
  };
  raf = requestAnimationFrame(render);

  return async function cleanup() {
    cancelAnimationFrame(raf);
    stream.stop();
    cam.stop();
    await tracker.dispose();
    renderer.dispose();
  };
}
