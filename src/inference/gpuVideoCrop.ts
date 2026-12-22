/**
 * Zero-leak WebGPU compute shader that unpacks packed `rgba8unorm` (`u32` per
 * pixel) directly into ImageNet-normalized NHWC `float32` `[1, S, S, 3]` on GPU.
 *
 * Avoids BOTH iOS Safari WebGPU video-texture bugs:
 * - `importExternalTexture(video)` ignores portrait rotation metadata (90° sideways)
 * - `copyExternalImageToTexture(video)` leaks WebKit GPU Process IOSurfaces (~20-30s OOM)
 * While still eliminating the JS float pixel loop and cutting CPU->GPU
 * upload bandwidth by 3x.
 */
function buildRgbaToNhwcWgsl(planeSize: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> rgbaBuf: array<u32>;
@group(0) @binding(1) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= ${planeSize}u) {
    return;
  }
  let p = rgbaBuf[idx];
  let base = idx * 3u;
  outBuf[base] = f32(p & 255u) * (4.3668122 / 255.0) - (0.485 * 4.3668122);
  outBuf[base + 1u] = f32((p >> 8u) & 255u) * (4.4642854 / 255.0) - (0.456 * 4.4642854);
  outBuf[base + 2u] = f32((p >> 16u) & 255u) * (4.4444447 / 255.0) - (0.406 * 4.4444447);
}
`;
}

export class GpuRgbaNormalizer {
  private readonly device: GPUDevice;
  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly rgbaBuffer: GPUBuffer;
  private readonly planeSize: number;
  private readonly rgbaBytes: number;
  private readonly workgroups: number;
  private cachedBindGroup: GPUBindGroup | null = null;
  private cachedOutBuf: GPUBuffer | null = null;
  private disposed = false;

  constructor(device: GPUDevice, inputSize = 448) {
    this.device = device;
    this.planeSize = inputSize * inputSize;
    this.rgbaBytes = this.planeSize * 4;
    this.workgroups = Math.ceil(this.planeSize / 256);

    const module = device.createShaderModule({ code: buildRgbaToNhwcWgsl(this.planeSize) });
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    this.bindGroupLayout = this.pipeline.getBindGroupLayout(0);
    this.rgbaBuffer = device.createBuffer({
      size: this.rgbaBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Uploads RGBA uint8 pixels and converts them on-GPU to normalized
   * NHWC float32 `[1, S, S, 3]` in `outGpuBuffer`. Zero per-frame GPU allocations.
   */
  uploadAndNormalize(rgba: Uint8ClampedArray, outGpuBuffer: GPUBuffer): boolean {
    if (this.disposed || rgba.byteLength < this.rgbaBytes) return false;
    try {
      this.device.queue.writeBuffer(
        this.rgbaBuffer,
        0,
        rgba.buffer,
        rgba.byteOffset,
        this.rgbaBytes
      );

      if (!this.cachedBindGroup || this.cachedOutBuf !== outGpuBuffer) {
        this.cachedOutBuf = outGpuBuffer;
        this.cachedBindGroup = this.device.createBindGroup({
          layout: this.bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: this.rgbaBuffer } },
            { binding: 1, resource: { buffer: outGpuBuffer } },
          ],
        });
      }

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.cachedBindGroup);
      pass.dispatchWorkgroups(this.workgroups, 1, 1);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      return true;
    } catch {
      return false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cachedBindGroup = null;
    this.rgbaBuffer.destroy();
  }
}
