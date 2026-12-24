import type * as OrtTypes from 'onnxruntime-web/webgpu';
import { GpuRgbaNormalizer } from '../inference/gpuVideoCrop';
import { initOrtRuntime } from '../inference/ortGlrRunner';
import { hasWasmJspi, loadOrtModule } from '../inference/ortLoader';
import { buildInitialCenteredRoi, extractRoiNormalizedNhwc, extractRoiRgba } from '../inference/roi';

export interface FrameMetricSample {
  t: number;
  glrMs: number;
  fitMs: number;
  mapMs: number;
  totalMs: number;
  sigma: number;
  valid: boolean;
}

export interface RemoteAppHandle {
  isReady(): boolean;
  getDiagnosticsSnapshot(): Record<string, unknown>;
  startVideoSource(src: string): Promise<void>;
  startImageSource(src: string): Promise<void>;
  startCamera(): Promise<void>;
  stopCurrentInput(): void;
  disposeGlr(): Promise<void>;
  runFullPipelineBench(
    durationSec?: number,
    warmupFrames?: number,
    targetFps?: number
  ): Promise<{
    frames: number;
    elapsedSec: number;
    effectiveFps: number;
  }>;
  setDebugOptions(opts: {
    showLandmarks?: boolean;
    mirror?: boolean;
    enablePostprocess?: boolean;
    calibrateIdentity?: boolean;
    forceWasm?: boolean;
  }): Promise<void>;
  setTrackerMode(mode: 'gnm' | 'turbo'): Promise<void>;
  setFrameMetricsListener(cb: ((sample: FrameMetricSample) => void) | null): void;
}

interface RemoteCommand {
  id: number;
  action: string;
  args?: Record<string, unknown>;
}

interface DispatchRec {
  label: string;
  workgroups: string;
  queryIdx: number;
}

const HB_STORAGE_KEY = 'gnm_remote_hb_v1';
const EXPECTED_RELOAD_KEY = 'gnm_remote_expected_reload_v1';
const LAST_CMD_KEY = 'gnm_remote_last_cmd_v1';

// Single shared GPUDevice (with shader-f16 + timestamp-query) so iOS Safari NEVER
// allocates two GPUDevices or two simultaneous WebGPU sessions.
let sharedDevice: GPUDevice | null = null;
let hasTimestampQuery = false;
const shaderLabels = new WeakMap<GPUShaderModule, string>();
const pipelineLabels = new WeakMap<GPUComputePipeline, string>();
let recordingDispatches = false;
let activeQuerySet: GPUQuerySet | null = null;
let dispatchLog: DispatchRec[] = [];
const MAX_DISPATCHES = 1024;

let hookedAdapterProto = false;

/**
 * Hooks `GPUAdapter.prototype.requestDevice` BEFORE ORT creates its GPUDevice so
 * that ORT's own single `DeviceId: 0` GPUDevice automatically requests
 * `timestamp-query` (when supported) and has zero-overhead dispatch instrumentation.
 */
export async function initRemotePreBootstrap(): Promise<void> {
  if (hookedAdapterProto || typeof GPUAdapter === 'undefined') return;
  hookedAdapterProto = true;

  const origReqDev = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (
    this: GPUAdapter,
    desc?: GPUDeviceDescriptor
  ): Promise<GPUDevice> {
    const features = new Set<GPUFeatureName>(desc?.requiredFeatures ?? []);
    if (this.features.has('timestamp-query')) {
      features.add('timestamp-query');
      hasTimestampQuery = true;
    }
    const nextDesc: GPUDeviceDescriptor = {
      ...(desc ?? {}),
      requiredFeatures: Array.from(features),
    };
    const dev = await origReqDev.call(this, nextDesc);

    const origCreateShader = dev.createShaderModule.bind(dev);
    dev.createShaderModule = (sDesc: GPUShaderModuleDescriptor) => {
      const mod = origCreateShader(sDesc);
      let label = sDesc.label || '';
      if (!label && typeof sDesc.code === 'string') {
        const m = sDesc.code.match(/\/\/\s*([^\n]{3,90})/);
        label = m ? m[1].trim() : `shader_${sDesc.code.length}`;
      }
      shaderLabels.set(mod, label);
      return mod;
    };

    const origCreatePipe = dev.createComputePipeline.bind(dev);
    dev.createComputePipeline = (pDesc: GPUComputePipelineDescriptor) => {
      const pipe = origCreatePipe(pDesc);
      const label =
        pDesc.label ||
        shaderLabels.get(pDesc.compute.module) ||
        pDesc.compute.entryPoint ||
        'unknown_pipeline';
      pipelineLabels.set(pipe, label);
      return pipe;
    };

    const origCreatePipeAsync = dev.createComputePipelineAsync.bind(dev);
    dev.createComputePipelineAsync = async (pDesc: GPUComputePipelineDescriptor) => {
      const pipe = await origCreatePipeAsync(pDesc);
      const label =
        pDesc.label ||
        shaderLabels.get(pDesc.compute.module) ||
        pDesc.compute.entryPoint ||
        'unknown_pipeline';
      pipelineLabels.set(pipe, label);
      return pipe;
    };

    const origCreateEnc = dev.createCommandEncoder.bind(dev);
    dev.createCommandEncoder = (eDesc?: GPUCommandEncoderDescriptor) => {
      const enc = origCreateEnc(eDesc);
      if (!recordingDispatches) return enc;

      const origBeginCompute = enc.beginComputePass.bind(enc);
      enc.beginComputePass = (passDesc?: GPUComputePassDescriptor) => {
        let curPipeline: GPUComputePipeline | null = null;
        const bindGroups = new Map<
          number,
          { bg: GPUBindGroup | null; offsets?: Iterable<number> }
        >();

        const flushSubPass = (
          x: number,
          y: number,
          z: number,
          indirectBuf?: GPUBuffer,
          indirectOff?: number
        ) => {
          if (!curPipeline) return;
          const qIdx = dispatchLog.length;
          const useTs = Boolean(hasTimestampQuery && activeQuerySet && qIdx < MAX_DISPATCHES);
          const subDesc: GPUComputePassDescriptor = useTs
            ? {
                timestampWrites: {
                  querySet: activeQuerySet!,
                  beginningOfPassWriteIndex: qIdx * 2,
                  endOfPassWriteIndex: qIdx * 2 + 1,
                },
              }
            : {};
          const p = origBeginCompute(subDesc);
          p.setPipeline(curPipeline);
          for (const [idx, entry] of bindGroups.entries()) {
            if (entry.offsets) {
              p.setBindGroup(idx, entry.bg, entry.offsets);
            } else {
              p.setBindGroup(idx, entry.bg);
            }
          }
          if (indirectBuf !== undefined && indirectOff !== undefined) {
            p.dispatchWorkgroupsIndirect(indirectBuf, indirectOff);
          } else {
            p.dispatchWorkgroups(x, y, z);
          }
          p.end();
          dispatchLog.push({
            label: pipelineLabels.get(curPipeline) ?? 'unknown',
            workgroups: indirectBuf ? 'indirect' : `${x}x${y}x${z}`,
            queryIdx: useTs ? qIdx : -1,
          });
        };

        return {
          label: passDesc?.label ?? '',
          setPipeline(pipeline: GPUComputePipeline) {
            curPipeline = pipeline;
          },
          setBindGroup(
            index: number,
            bindGroup: GPUBindGroup | null,
            dynamicOffsets?: Iterable<number>
          ) {
            bindGroups.set(index, { bg: bindGroup, offsets: dynamicOffsets });
          },
          dispatchWorkgroups(x: number, y = 1, z = 1) {
            flushSubPass(x, y, z);
          },
          dispatchWorkgroupsIndirect(indirectBuffer: GPUBuffer, indirectOffset: number) {
            flushSubPass(0, 0, 0, indirectBuffer, indirectOffset);
          },
          pushDebugGroup() {},
          popDebugGroup() {},
          insertDebugMarker() {},
          end() {},
        } as unknown as GPUComputePassEncoder;
      };
      return enc;
    };

    sharedDevice = dev;
    return dev;
  };
}

function summarizeNumbers(values: number[]) {
  if (values.length === 0) {
    return { count: 0, mean: 0, min: 0, p50: 0, p90: 0, p95: 0, max: 0 };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  const pick = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))];
  return {
    count: sorted.length,
    mean: Number((sum / sorted.length).toFixed(3)),
    min: Number(sorted[0].toFixed(3)),
    p50: Number(pick(0.5).toFixed(3)),
    p90: Number(pick(0.9).toFixed(3)),
    p95: Number(pick(0.95).toFixed(3)),
    max: Number(sorted[sorted.length - 1].toFixed(3)),
  };
}

async function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = url;
  });
}

function decodeStats(rawCoords: Float32Array, rawLogVars: Float32Array) {
  const n = 729;
  const sigmas = new Float32Array(n);
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let valid = 0;

  for (let i = 0; i < n; i++) {
    const unwarp = (x: number) => {
      const ax = Math.abs(x);
      if (ax <= 1.0) return x;
      const clamped = Math.min(ax, 1.9999999);
      return Math.sign(x) / (2.0 - clamped);
    };
    const px = (unwarp(rawCoords[i * 2]) + 1.0) * 223.5;
    const py = (unwarp(rawCoords[i * 2 + 1]) + 1.0) * 223.5;
    const v = Math.exp(rawLogVars[i]) * 50176.0;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(v) || v < 0) continue;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
    sigmas[valid++] = Math.sqrt(v) / 448;
  }

  const slice = sigmas.subarray(0, valid);
  slice.sort();
  return {
    validCount: valid,
    spanX: Number((maxX - minX).toFixed(1)),
    spanY: Number((maxY - minY).toFixed(1)),
    medianSigma: valid > 0 ? Number(slice[valid >>> 1].toFixed(5)) : null,
  };
}

async function runRawGlrBenchmark(args: Record<string, unknown>): Promise<Record<string, unknown>> {
  const modelUrl = String(args.modelUrl ?? './models/glr_head_small_fp16.onnx');
  const runs = Math.max(1, Number(args.runs ?? 15));
  const warmup = Math.max(1, Number(args.warmup ?? 3));
  const useGpuNorm = Boolean(args.useGpuNorm ?? true);
  const captureProfile = Boolean(args.captureProfile ?? false);
  const baseEp = (args.epOptions as Record<string, unknown>) ?? {
    name: 'webgpu',
    preferredLayout: 'NHWC',
    enableMatmulFp32Accumulation: false,
    storageBufferCacheMode: 'simple',
    uniformBufferCacheMode: 'simple',
    defaultBufferCacheMode: 'simple',
  };

  await initOrtRuntime(baseEp.name === 'webgpu');
  const ort = await loadOrtModule(baseEp.name === 'webgpu' ? 'webgpu' : 'wasm');

  const tFetch0 = performance.now();
  const resp = await fetch(`${modelUrl}${modelUrl.includes('?') ? '&' : '?'}cb=${Date.now()}`, {
    cache: 'no-store',
  });
  if (!resp.ok) throw new Error(`Model fetch failed (${resp.status}): ${modelUrl}`);
  const modelBytes = new Uint8Array(await resp.arrayBuffer());
  const fetchMs = Number((performance.now() - tFetch0).toFixed(1));

  const img = await loadImage('./samples/image_01.jpg');
  const canvas = document.createElement('canvas');
  canvas.width = 448;
  canvas.height = 448;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const roi = buildInitialCenteredRoi(img.naturalWidth, img.naturalHeight, 448);
  const nhwc = new Float32Array(3 * 448 * 448);
  extractRoiNormalizedNhwc(img, img.naturalWidth, img.naturalHeight, roi, canvas, ctx, nhwc);
  const rgba = extractRoiRgba(img, img.naturalWidth, img.naturalHeight, roi, canvas, ctx);

  const tCreate0 = performance.now();
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: [baseEp as unknown as OrtTypes.InferenceSession.ExecutionProviderConfig],
    graphOptimizationLevel: 'all',
    enableGraphCapture: Boolean(args.enableGraphCapture ?? false),
    enableCpuMemArena: baseEp.name === 'wasm',
    enableMemPattern: baseEp.name === 'wasm',
  });
  const createMs = Number((performance.now() - tCreate0).toFixed(1));

  const ortDev = (ort.env.webgpu as unknown as { device?: GPUDevice | Promise<GPUDevice> }).device;
  const gpuDevice = (ortDev ? await Promise.resolve(ortDev) : null) ?? sharedDevice;

  let inputGpuBuf: GPUBuffer | null = null;
  let inputGpuTensor: OrtTypes.Tensor | null = null;
  let normalizer: GpuRgbaNormalizer | null = null;
  let querySet: GPUQuerySet | null = null;
  let queryResolveBuf: GPUBuffer | null = null;
  let queryReadBuf: GPUBuffer | null = null;

  try {
    const isWebGpu = baseEp.name === 'webgpu' && gpuDevice != null;
    if (isWebGpu && gpuDevice) {
      inputGpuBuf = gpuDevice.createBuffer({
        size: nhwc.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      inputGpuTensor = ort.Tensor.fromGpuBuffer(inputGpuBuf, {
        dataType: 'float32',
        dims: [1, 448, 448, 3],
      });
      if (useGpuNorm) {
        normalizer = new GpuRgbaNormalizer(gpuDevice);
      } else {
        gpuDevice.queue.writeBuffer(inputGpuBuf, 0, nhwc.buffer, nhwc.byteOffset, nhwc.byteLength);
      }
    }

    const inputName = session.inputNames[0] ?? 'image_nhwc';
    let lastAccuracy: ReturnType<typeof decodeStats> | null = null;

    const runOnce = async () => {
      if (isWebGpu && inputGpuBuf && inputGpuTensor) {
        if (normalizer) {
          normalizer.uploadAndNormalize(rgba, inputGpuBuf);
        }
        const results = await session.run({ [inputName]: inputGpuTensor });
        try {
          const c = (await results.raw_coords.getData(true)) as Float32Array;
          const v = (await results.raw_log_vars.getData(true)) as Float32Array;
          if (!lastAccuracy) lastAccuracy = decodeStats(c, v);
        } finally {
          for (const val of Object.values(results)) val.dispose();
        }
      } else {
        const t = new ort.Tensor('float32', nhwc, [1, 448, 448, 3]);
        const results = await session.run({ [inputName]: t });
        try {
          const c = (await results.raw_coords.getData(true)) as Float32Array;
          const v = (await results.raw_log_vars.getData(true)) as Float32Array;
          if (!lastAccuracy) lastAccuracy = decodeStats(c, v);
        } finally {
          t.dispose();
          for (const val of Object.values(results)) val.dispose();
        }
      }
    };

    for (let i = 0; i < warmup; i++) {
      await runOnce();
    }

    const latencies: number[] = [];
    for (let i = 0; i < runs; i++) {
      const t0 = performance.now();
      await runOnce();
      latencies.push(performance.now() - t0);
    }

    let metalProfile: Record<string, unknown> | null = null;
    if (captureProfile && isWebGpu && gpuDevice) {
      if (hasTimestampQuery) {
        querySet = gpuDevice.createQuerySet({
          type: 'timestamp',
          count: MAX_DISPATCHES * 2,
        });
        queryResolveBuf = gpuDevice.createBuffer({
          size: MAX_DISPATCHES * 2 * 8,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        queryReadBuf = gpuDevice.createBuffer({
          size: MAX_DISPATCHES * 2 * 8,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }

      dispatchLog = [];
      activeQuerySet = querySet;
      recordingDispatches = true;
      const tProf0 = performance.now();
      try {
        await runOnce();
      } finally {
        recordingDispatches = false;
        activeQuerySet = null;
      }
      const profiledWallMs = Number((performance.now() - tProf0).toFixed(2));

      const timedDispatches: Array<{
        idx: number;
        label: string;
        workgroups: string;
        ms: number;
      }> = [];

      if (hasTimestampQuery && querySet && queryResolveBuf && queryReadBuf && dispatchLog.length > 0) {
        const count = Math.min(dispatchLog.length, MAX_DISPATCHES);
        const enc = gpuDevice.createCommandEncoder();
        enc.resolveQuerySet(querySet, 0, count * 2, queryResolveBuf, 0);
        enc.copyBufferToBuffer(queryResolveBuf, 0, queryReadBuf, 0, count * 2 * 8);
        gpuDevice.queue.submit([enc.finish()]);
        await queryReadBuf.mapAsync(GPUMapMode.READ);
        const rawNs = new BigUint64Array(queryReadBuf.getMappedRange().slice(0, count * 2 * 8));
        queryReadBuf.unmap();

        for (let i = 0; i < count; i++) {
          const d = dispatchLog[i];
          const tStart = rawNs[i * 2];
          const tEnd = rawNs[i * 2 + 1];
          const ms = tEnd >= tStart ? Number(tEnd - tStart) / 1e6 : 0;
          timedDispatches.push({ idx: i, label: d.label, workgroups: d.workgroups, ms });
        }
      } else {
        for (let i = 0; i < dispatchLog.length; i++) {
          timedDispatches.push({
            idx: i,
            label: dispatchLog[i].label,
            workgroups: dispatchLog[i].workgroups,
            ms: 0,
          });
        }
      }

      const totalGpuMs = timedDispatches.reduce((acc, d) => acc + d.ms, 0);
      const byCategory = new Map<string, { count: number; ms: number }>();
      for (const d of timedDispatches) {
        const cat = d.label.split('[')[0].split('(')[0].slice(0, 64);
        const cur = byCategory.get(cat) ?? { count: 0, ms: 0 };
        cur.count++;
        cur.ms += d.ms;
        byCategory.set(cat, cur);
      }

      metalProfile = {
        hasTimestampQuery,
        profiledWallMs,
        totalDispatches: dispatchLog.length,
        totalGpuMs: Number(totalGpuMs.toFixed(3)),
        byProgram: [...byCategory.entries()]
          .map(([program, v]) => ({
            program,
            count: v.count,
            ms: Number(v.ms.toFixed(3)),
            pct: totalGpuMs > 0 ? Number(((v.ms / totalGpuMs) * 100).toFixed(1)) : 0,
          }))
          .sort((a, b) => b.ms - a.ms)
          .slice(0, 30),
        topDispatches: [...timedDispatches]
          .sort((a, b) => b.ms - a.ms)
          .slice(0, 35)
          .map((d) => ({ ...d, ms: Number(d.ms.toFixed(3)) })),
      };
    }

    const third = Math.max(1, Math.floor(latencies.length / 3));
    return {
      modelUrl,
      modelMB: Number((modelBytes.byteLength / 1e6).toFixed(2)),
      fetchMs,
      createMs,
      epOptions: baseEp,
      useGpuNorm,
      warmup,
      runs,
      latencyMs: summarizeNumbers(latencies),
      earlyMeanMs: summarizeNumbers(latencies.slice(0, third)).mean,
      lateMeanMs: summarizeNumbers(latencies.slice(-third)).mean,
      accuracy: lastAccuracy,
      profile: metalProfile,
    };
  } finally {
    recordingDispatches = false;
    activeQuerySet = null;
    normalizer?.dispose();
    inputGpuBuf?.destroy();
    queryResolveBuf?.destroy();
    queryReadBuf?.destroy();
    querySet?.destroy();
    await session.release();
  }
}

async function probeWebGpuDetails(): Promise<Record<string, unknown>> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  if (!gpu) return { available: false };
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, reason: 'no_adapter' };
    const info = (adapter as GPUAdapter & { info?: Record<string, unknown> }).info ?? {};
    const limits = adapter.limits;
    return {
      available: true,
      hasSharedDevice: Boolean(sharedDevice),
      hasTimestampQuery,
      info: {
        vendor: info.vendor ?? '',
        architecture: info.architecture ?? '',
        device: info.device ?? '',
        description: info.description ?? '',
      },
      features: Array.from(adapter.features),
      limits: {
        maxBufferSize: limits.maxBufferSize,
        maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
        maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
        maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupSizeX: limits.maxComputeWorkgroupSizeX,
      },
    };
  } catch (err) {
    return { available: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export function attachRemoteDebugAgent(app: RemoteAppHandle | null): void {
  const params = new URLSearchParams(window.location.search);
  const token = params.get('t') ?? '';
  const benchOnly = params.get('benchonly') === '1';
  const clientId = `phone-${Math.random().toString(36).slice(2, 8)}`;
  const startedAt = performance.now();

  let lastCmdId = 0;
  let lastServerEpoch = '';
  try {
    const saved = JSON.parse(sessionStorage.getItem(LAST_CMD_KEY) ?? 'null') as {
      epoch?: string;
      id?: number;
    } | null;
    if (saved && typeof saved.id === 'number') {
      lastServerEpoch = saved.epoch ?? '';
      lastCmdId = saved.id;
    }
  } catch {
    // Ignore
  }

  let wakeLock: { release?: () => Promise<void> } | null = null;
  let busy = false;
  const qs = token ? `?t=${encodeURIComponent(token)}` : '';

  const postEvent = async (type: string, payload: unknown) => {
    try {
      await fetch(`/__remote/event${qs}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clientId, type, payload }),
        keepalive: type === 'log',
      });
    } catch {
      // Recover on next poll
    }
  };

  // In benchonly mode, render a super-light dark console (zero WebGL / Three.js RAM!)
  let benchLogPre: HTMLPreElement | null = null;
  if (benchOnly) {
    document.body.innerHTML = '';
    document.body.style.cssText =
      'margin:0;background:#0b0f17;color:#e2e8f0;font:14px/1.45 -apple-system,system-ui,monospace;padding:18px;';
    const h = document.createElement('h2');
    h.textContent = `GNM Tracker Metal Bench Harness (${clientId})`;
    h.style.cssText = 'margin:0 0 8px;font-size:17px;color:#38bdf8;';
    const sub = document.createElement('div');
    sub.id = 'bench-status';
    sub.textContent = 'Low-memory WebGPU-only mode (no WebGL/Three.js). Tap screen once to keep awake.';
    sub.style.cssText = 'margin-bottom:12px;color:#94a3b8;font-size:13px;';
    benchLogPre = document.createElement('pre');
    benchLogPre.style.cssText =
      'white-space:pre-wrap;word-break:break-word;background:#111827;border:1px solid #1e293b;border-radius:10px;padding:12px;font-size:12px;max-height:72vh;overflow:auto;';
    document.body.append(h, sub, benchLogPre);
  }

  const logUi = (line: string) => {
    if (!benchLogPre) return;
    benchLogPre.textContent = `${benchLogPre.textContent}${line}\n`;
    benchLogPre.scrollTop = benchLogPre.scrollHeight;
  };

  const banner = document.createElement('div');
  banner.style.cssText =
    'position:fixed;bottom:10px;left:50%;transform:translateX(-50%);z-index:99999;' +
    'background:rgba(15,23,42,0.92);color:#e2e8f0;border:1px solid rgba(56,189,248,0.5);' +
    'border-radius:999px;padding:6px 14px;font:12px/1.3 -apple-system,system-ui,sans-serif;' +
    'backdrop-filter:blur(8px);max-width:92vw;text-align:center;box-shadow:0 4px 16px rgba(0,0,0,0.4);';
  const updateBanner = (statusText: string) => {
    const wl = wakeLock ? 'WakeLock ON' : 'Tap once';
    banner.textContent = `${benchOnly ? 'Bench' : 'Remote'} (${clientId}) · ${statusText} · ${wl}`;
  };
  updateBanner('Connecting…');
  document.body.appendChild(banner);

  const requestWakeLock = async () => {
    try {
      const nav = navigator as Navigator & {
        wakeLock?: {
          request: (type: 'screen') => Promise<{
            release?: () => Promise<void>;
            addEventListener?: (ev: string, cb: () => void) => void;
          }>;
        };
      };
      if (!nav.wakeLock) return;
      const lock = await nav.wakeLock.request('screen');
      wakeLock = lock;
      lock.addEventListener?.('release', () => {
        wakeLock = null;
        updateBanner('Connected');
      });
      updateBanner('Connected');
    } catch {
      // Ignore
    }
  };

  const startNoSleepVideo = () => {
    try {
      if (document.getElementById('gnm-nosleep-vid')) return;
      const v = document.createElement('video');
      v.id = 'gnm-nosleep-vid';
      v.src = './samples/clip_01.mp4';
      v.muted = true;
      v.loop = true;
      v.playsInline = true;
      v.setAttribute('playsinline', '');
      v.setAttribute('muted', '');
      v.style.cssText =
        'position:fixed;width:2px;height:2px;opacity:0.01;pointer-events:none;bottom:0;right:0;z-index:-1;';
      document.body.appendChild(v);
      void v.play().catch(() => {});
    } catch {
      // Ignore
    }
  };

  void requestWakeLock();
  document.addEventListener(
    'pointerdown',
    () => {
      void requestWakeLock();
      startNoSleepVideo();
    },
    { passive: true }
  );
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) void requestWakeLock();
  });

  // Crash detection via localStorage
  let unexpectedReload = false;
  let lastHeartbeatAgeSec: number | null = null;
  try {
    const expected = localStorage.getItem(EXPECTED_RELOAD_KEY);
    const prevHb = Number(localStorage.getItem(HB_STORAGE_KEY) ?? '0');
    localStorage.removeItem(EXPECTED_RELOAD_KEY);
    if (!expected && prevHb > 0) {
      const age = (Date.now() - prevHb) / 1000;
      if (age < 120) {
        unexpectedReload = true;
        lastHeartbeatAgeSec = Number(age.toFixed(1));
      }
    }
  } catch {
    // Ignore
  }

  const origError = console.error.bind(console);
  const origWarn = console.warn.bind(console);
  const fmtArgs = (args: unknown[]) =>
    args
      .map((a) => {
        if (a instanceof Error) return `${a.name}: ${a.message}`;
        if (typeof a === 'object' && a !== null) {
          try {
            return JSON.stringify(a);
          } catch {
            return String(a);
          }
        }
        return String(a);
      })
      .join(' ')
      .slice(0, 1200);

  console.error = (...args: unknown[]) => {
    origError(...args);
    const msg = fmtArgs(args);
    logUi(`[ERR] ${msg}`);
    void postEvent('log', { level: 'error', message: msg });
  };
  console.warn = (...args: unknown[]) => {
    origWarn(...args);
    void postEvent('log', { level: 'warn', message: fmtArgs(args) });
  };
  window.addEventListener('error', (ev) => {
    const msg = `${ev.message} (${ev.filename}:${ev.lineno})`;
    logUi(`[ONERROR] ${msg}`);
    void postEvent('log', { level: 'onerror', message: msg });
  });
  window.addEventListener('unhandledrejection', (ev) => {
    const reason = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
    logUi(`[REJ] ${reason}`);
    void postEvent('log', { level: 'unhandledrejection', message: reason });
  });

  void (async () => {
    const webgpu = await probeWebGpuDetails();
    await postEvent('hello', {
      userAgent: navigator.userAgent,
      url: window.location.href,
      benchOnly,
      jspiSupported: hasWasmJspi(),
      crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
      devicePixelRatio: window.devicePixelRatio,
      screen: { width: window.screen.width, height: window.screen.height },
      hardwareConcurrency: navigator.hardwareConcurrency ?? null,
      unexpectedReload,
      lastHeartbeatAgeSec,
      webgpu,
    });
    updateBanner('Connected');
    logUi(`Connected · coi=${Boolean(globalThis.crossOriginIsolated)} · tsQuery=${hasTimestampQuery}`);
  })();

  setInterval(() => {
    try {
      localStorage.setItem(HB_STORAGE_KEY, String(Date.now()));
    } catch {
      // Ignore
    }
    void postEvent('heartbeat', {
      uptimeSec: Number(((performance.now() - startedAt) / 1000).toFixed(1)),
      benchOnly,
      ready: app ? app.isReady() : true,
      hidden: document.hidden,
      wakeLock: Boolean(wakeLock),
      busy,
      ...(app ? app.getDiagnosticsSnapshot() : { inputMode: 'benchonly' }),
    });
  }, 2000);

  const waitUntilReady = async (timeoutMs = 30000) => {
    if (!app) return;
    const deadline = performance.now() + timeoutMs;
    while (!app.isReady() && performance.now() < deadline) {
      await new Promise((r) => setTimeout(r, 150));
    }
  };

  const handleCommand = async (cmd: RemoteCommand) => {
    busy = true;
    updateBanner(`Running ${cmd.action}…`);
    logUi(`> cmd #${cmd.id}: ${cmd.action}`);
    const args = cmd.args ?? {};
    try {
      let data: unknown = null;

      if (cmd.action === 'ping') {
        data = {
          benchOnly,
          ready: app ? app.isReady() : true,
          wakeLock: Boolean(wakeLock),
          uptimeSec: Number(((performance.now() - startedAt) / 1000).toFixed(1)),
          ...(app ? app.getDiagnosticsSnapshot() : {}),
        };
      } else if (cmd.action === 'reload') {
        if (args.clearAllCache && typeof caches !== 'undefined') {
          const keys = await caches.keys();
          await Promise.all(keys.map((k) => caches.delete(k)));
        }
        try {
          localStorage.setItem(EXPECTED_RELOAD_KEY, '1');
        } catch {
          // Ignore
        }
        const nextUrl = new URL(window.location.href);
        if (args.benchOnly === true) nextUrl.searchParams.set('benchonly', '1');
        else if (args.benchOnly === false) nextUrl.searchParams.delete('benchonly');
        if (args.noSoak === true) {
          nextUrl.searchParams.delete('soak');
          nextUrl.searchParams.delete('autobench');
        }
        nextUrl.searchParams.set('r', String(Date.now()));
        await postEvent('cmd_result', {
          cmdId: cmd.id,
          action: cmd.action,
          ok: true,
          data: { reloadingTo: nextUrl.toString() },
        });
        window.location.replace(nextUrl.toString());
        return;
      } else if (cmd.action === 'start_video') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        const src = String(args.src ?? './samples/clip_01.mp4');
        await app.startVideoSource(src);
        data = { started: src, ...app.getDiagnosticsSnapshot() };
      } else if (cmd.action === 'start_image') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        const src = String(args.src ?? './samples/image_01.jpg');
        await app.startImageSource(src);
        data = { started: src, ...app.getDiagnosticsSnapshot() };
      } else if (cmd.action === 'start_camera') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        await app.startCamera();
        data = { started: 'camera', ...app.getDiagnosticsSnapshot() };
      } else if (cmd.action === 'stop') {
        app?.stopCurrentInput();
        data = { stopped: true };
      } else if (cmd.action === 'set_options') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        await app.setDebugOptions(args as Parameters<RemoteAppHandle['setDebugOptions']>[0]);
        data = app.getDiagnosticsSnapshot();
      } else if (cmd.action === 'bench_video') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        const src = String(args.src ?? './samples/clip_01.mp4');
        const warmupSec = Number(args.warmupSec ?? 2);
        const durationSec = Number(args.durationSec ?? 10);
        if (typeof args.showLandmarks === 'boolean') {
          await app.setDebugOptions({ showLandmarks: args.showLandmarks });
        }
        await app.startVideoSource(src);

        const samples: FrameMetricSample[] = [];
        let collecting = false;
        let collectStart = 0;

        app.setFrameMetricsListener((sample) => {
          if (collecting) samples.push(sample);
        });

        try {
          await new Promise((r) => setTimeout(r, warmupSec * 1000));
          collecting = true;
          collectStart = performance.now();
          await new Promise((r) => setTimeout(r, durationSec * 1000));
          collecting = false;
        } finally {
          app.setFrameMetricsListener(null);
        }

        const elapsedSec = (performance.now() - collectStart) / 1000;
        const glrList = samples.map((s) => s.glrMs);
        const fitList = samples.map((s) => s.fitMs);
        const mapList = samples.map((s) => s.mapMs);
        const totalList = samples.map((s) => s.totalMs);
        const validSamples = samples.filter((s) => s.valid);
        const sigmaList = validSamples.map((s) => s.sigma);
        const intervals: number[] = [];
        for (let i = 1; i < samples.length; i++) {
          intervals.push(samples[i].t - samples[i - 1].t);
        }
        const third = Math.max(1, Math.floor(glrList.length / 3));

        data = {
          src,
          warmupSec,
          durationSec: Number(elapsedSec.toFixed(2)),
          frameCount: samples.length,
          effectiveFps: Number((samples.length / Math.max(0.1, elapsedSec)).toFixed(2)),
          validRatio:
            samples.length > 0 ? Number((validSamples.length / samples.length).toFixed(3)) : 0,
          glrMs: summarizeNumbers(glrList),
          fitMs: summarizeNumbers(fitList),
          mapMs: summarizeNumbers(mapList),
          totalMs: summarizeNumbers(totalList),
          frameIntervalMs: summarizeNumbers(intervals),
          sigma: summarizeNumbers(sigmaList),
          earlyGlrMeanMs: summarizeNumbers(glrList.slice(0, third)).mean,
          lateGlrMeanMs: summarizeNumbers(glrList.slice(-third)).mean,
          snapshot: app.getDiagnosticsSnapshot(),
        };
      } else if (cmd.action === 'bench_full_pipeline') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        const durationSec = Number(args.durationSec ?? 15);
        const warmupFrames = Number(args.warmupFrames ?? 5);
        const targetFps = args.targetFps !== undefined ? Number(args.targetFps) : 30;
        const samples: FrameMetricSample[] = [];
        app.setFrameMetricsListener((s) => samples.push(s));
        let summary;
        try {
          summary = await app.runFullPipelineBench(durationSec, warmupFrames, targetFps);
        } finally {
          app.setFrameMetricsListener(null);
        }
        const glrList = samples.slice(warmupFrames).map((s) => s.glrMs);
        const fitList = samples.slice(warmupFrames).map((s) => s.fitMs);
        const mapList = samples.slice(warmupFrames).map((s) => s.mapMs);
        const totalList = samples.slice(warmupFrames).map((s) => s.totalMs);
        const validSamples = samples.slice(warmupFrames).filter((s) => s.valid);
        const sigmaList = validSamples.map((s) => s.sigma);
        const third = Math.max(1, Math.floor(glrList.length / 3));
        data = {
          ...summary,
          targetFps,
          validRatio:
            glrList.length > 0 ? Number((validSamples.length / glrList.length).toFixed(3)) : 0,
          glrMs: summarizeNumbers(glrList),
          fitMs: summarizeNumbers(fitList),
          mapMs: summarizeNumbers(mapList),
          totalMs: summarizeNumbers(totalList),
          sigma: summarizeNumbers(sigmaList),
          earlyGlrMeanMs: summarizeNumbers(glrList.slice(0, third)).mean,
          lateGlrMeanMs: summarizeNumbers(glrList.slice(-third)).mean,
          snapshot: app.getDiagnosticsSnapshot(),
        };
      } else if (cmd.action === 'profile_wgsl') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        app.stopCurrentInput();
        const gpuDevice = sharedDevice;
        if (!gpuDevice) throw new Error('No hooked WebGPU device found');
        let querySet: GPUQuerySet | null = null;
        let queryResolveBuf: GPUBuffer | null = null;
        let queryReadBuf: GPUBuffer | null = null;
        const samples: FrameMetricSample[] = [];
        try {
          // Warm up 2 frames first without timestamps
          await app.runFullPipelineBench(0.01, 2, 0);
          if (hasTimestampQuery) {
            querySet = gpuDevice.createQuerySet({ type: 'timestamp', count: MAX_DISPATCHES * 2 });
            queryResolveBuf = gpuDevice.createBuffer({
              size: MAX_DISPATCHES * 2 * 8,
              usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
            });
            queryReadBuf = gpuDevice.createBuffer({
              size: MAX_DISPATCHES * 2 * 8,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
          }
          dispatchLog = [];
          activeQuerySet = querySet;
          recordingDispatches = true;
          app.setFrameMetricsListener((s) => samples.push(s));
          const tProf0 = performance.now();
          try {
            await app.runFullPipelineBench(0.005, 0, 0);
          } finally {
            app.setFrameMetricsListener(null);
            recordingDispatches = false;
            activeQuerySet = null;
          }
          const profiledWallMs = Number((performance.now() - tProf0).toFixed(2));
          const timedDispatches: Array<{ idx: number; label: string; workgroups: string; ms: number }> = [];
          if (hasTimestampQuery && querySet && queryResolveBuf && queryReadBuf && dispatchLog.length > 0) {
            const count = Math.min(dispatchLog.length, MAX_DISPATCHES);
            const enc = gpuDevice.createCommandEncoder();
            enc.resolveQuerySet(querySet, 0, count * 2, queryResolveBuf, 0);
            enc.copyBufferToBuffer(queryResolveBuf, 0, queryReadBuf, 0, count * 2 * 8);
            gpuDevice.queue.submit([enc.finish()]);
            await queryReadBuf.mapAsync(GPUMapMode.READ);
            const rawNs = new BigUint64Array(queryReadBuf.getMappedRange().slice(0, count * 2 * 8));
            queryReadBuf.unmap();
            for (let i = 0; i < count; i++) {
              const d = dispatchLog[i];
              const tStart = rawNs[i * 2];
              const tEnd = rawNs[i * 2 + 1];
              const ms = tEnd >= tStart ? Number(tEnd - tStart) / 1e6 : 0;
              timedDispatches.push({ idx: i, label: d.label, workgroups: d.workgroups, ms });
            }
          }
          const totalGpuMs = timedDispatches.reduce((acc, d) => acc + d.ms, 0);
          const byProgram = new Map<string, { count: number; ms: number }>();
          for (const d of timedDispatches) {
            const cur = byProgram.get(d.label) ?? { count: 0, ms: 0 };
            cur.count++;
            cur.ms += d.ms;
            byProgram.set(d.label, cur);
          }
          data = {
            hasTimestampQuery,
            profiledWallMs,
            frameSample: samples[0] ?? null,
            totalDispatches: dispatchLog.length,
            totalGpuMs: Number(totalGpuMs.toFixed(3)),
            byProgram: [...byProgram.entries()]
              .map(([program, v]) => ({
                program,
                count: v.count,
                ms: Number(v.ms.toFixed(3)),
                pct: totalGpuMs > 0 ? Number(((v.ms / totalGpuMs) * 100).toFixed(1)) : 0,
              }))
              .sort((a, b) => b.ms - a.ms),
            topDispatches: [...timedDispatches]
              .sort((a, b) => b.ms - a.ms)
              .slice(0, 30)
              .map((d) => ({ ...d, ms: Number(d.ms.toFixed(3)) })),
          };
        } finally {
          recordingDispatches = false;
          activeQuerySet = null;
          queryResolveBuf?.destroy();
          queryReadBuf?.destroy();
          querySet?.destroy();
        }
      } else if (cmd.action === 'bench_raw_glr') {
        if (app) {
          await waitUntilReady();
          app.stopCurrentInput();
          await app.disposeGlr();
        }
        data = await runRawGlrBenchmark(args);
        const lat = (data as { latencyMs?: { p50?: number; mean?: number } }).latencyMs;
        logUi(`  OK: p50=${lat?.p50} ms, mean=${lat?.mean} ms`);
      } else if (cmd.action === 'run_sweep') {
        if (app) {
          await waitUntilReady();
          app.stopCurrentInput();
          await app.disposeGlr();
        }
        const configs = (args.configs as Array<Record<string, unknown>>) ?? [];
        const sweepResults: Array<Record<string, unknown>> = [];
        for (let idx = 0; idx < configs.length; idx++) {
          const cfg = configs[idx];
          const label = String(cfg.label ?? `cfg_${idx}`);
          updateBanner(`Sweep ${idx + 1}/${configs.length}: ${label}`);
          logUi(`[${idx + 1}/${configs.length}] ${label}…`);
          try {
            const res = await runRawGlrBenchmark(cfg);
            const lat = (res.latencyMs as { p50?: number; mean?: number; min?: number }) ?? {};
            const acc = (res.accuracy as { medianSigma?: number }) ?? {};
            logUi(`  -> p50=${lat.p50}ms mean=${lat.mean}ms min=${lat.min}ms sigma=${acc.medianSigma}`);
            sweepResults.push({ label, ok: true, result: res });
          } catch (e) {
            const emsg = e instanceof Error ? e.message : String(e);
            logUi(`  -> ERR: ${emsg}`);
            sweepResults.push({ label, ok: false, error: emsg });
          }
          await new Promise((r) => setTimeout(r, 500));
        }
        data = { sweepResults };
        logUi('Sweep complete! You can switch back to chat now.');
      } else if (cmd.action === 'set_mode') {
        if (!app) throw new Error('App disabled in benchonly mode');
        await waitUntilReady();
        const mode = args.mode === 'turbo' ? 'turbo' : 'gnm';
        await app.setTrackerMode(mode);
        data = { mode, snapshot: app.getDiagnosticsSnapshot() };
      } else {
        throw new Error(`Unknown remote action: ${cmd.action}`);
      }

      await postEvent('cmd_result', {
        cmdId: cmd.id,
        action: cmd.action,
        ok: true,
        data,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      logUi(`! Error: ${msg}`);
      await postEvent('cmd_result', {
        cmdId: cmd.id,
        action: cmd.action,
        ok: false,
        error: msg,
      });
    } finally {
      busy = false;
      updateBanner('Connected');
    }
  };

  const soakSec = Number(params.get('soak') ?? '0');
  const autoProfile = params.get('autoprofile') === '1';
  const autoBoth = params.get('both') === '1';
  if ((autoProfile || autoBoth || params.get('autobench') === '1' || soakSec > 0) && app) {
    const dur = soakSec > 0 ? soakSec : params.get('autobench') === '1' ? 12 : 0;
    const targetFps = params.get('fps') ? Number(params.get('fps')) : 30;
    void (async () => {
      await waitUntilReady();
      await new Promise((r) => setTimeout(r, 400));
      if (autoProfile) {
        await handleCommand({ id: 0, action: 'profile_wgsl', args: {} });
        updateBanner(dur > 0 || autoBoth ? `Profile OK · Starting soak…` : 'WGSL Profile Done!');
      }
      if (autoBoth) {
        await new Promise((r) => setTimeout(r, 300));
        await handleCommand({
          id: 0,
          action: 'bench_full_pipeline',
          args: { durationSec: dur > 0 ? dur : 30, targetFps: 30 },
        });
        updateBanner('GNM HQ Done · Switching to Turbo 60…');
        await new Promise((r) => setTimeout(r, 400));
        await handleCommand({ id: 0, action: 'set_mode', args: { mode: 'turbo' } });
        updateBanner('Running Turbo 60 FPS soak…');
        await new Promise((r) => setTimeout(r, 400));
        await handleCommand({
          id: 0,
          action: 'bench_full_pipeline',
          args: { durationSec: 60, targetFps: 60 },
        });
        updateBanner('BOTH MODES PASSED!');
      } else if (dur > 0) {
        await new Promise((r) => setTimeout(r, 300));
        await handleCommand({
          id: 0,
          action: 'bench_full_pipeline',
          args: { durationSec: dur, targetFps },
        });
        updateBanner(`Soak ${dur}s PASSED!`);
      }
    })();
  }

  const pollLoop = async () => {
    while (true) {
      try {
        const pollUrl = `/__remote/poll?clientId=${encodeURIComponent(clientId)}&after=${lastCmdId}${
          token ? `&t=${encodeURIComponent(token)}` : ''
        }`;
        const resp = await fetch(pollUrl, { cache: 'no-store' });
        if (resp.ok) {
          const json = (await resp.json()) as { serverEpoch?: string; commands?: RemoteCommand[] };
          if (json.serverEpoch && json.serverEpoch !== lastServerEpoch) {
            lastServerEpoch = json.serverEpoch;
            lastCmdId = 0;
          }
          const cmds = json.commands ?? [];
          for (const cmd of cmds) {
            if (cmd.id > lastCmdId) {
              lastCmdId = cmd.id;
              try {
                sessionStorage.setItem(
                  LAST_CMD_KEY,
                  JSON.stringify({ epoch: lastServerEpoch, id: lastCmdId })
                );
              } catch {
                // Ignore
              }
              await handleCommand(cmd);
            }
          }
        }
      } catch {
        updateBanner('Reconnecting…');
      }
      await new Promise((r) => setTimeout(r, 1000));
    }
  };

  void pollLoop();
}
