const GLR_SIZE = 448;
const PLANE_SIZE = GLR_SIZE * GLR_SIZE; // 200,704 pixels
const RGBA_BYTES = PLANE_SIZE * 4; // 802,816 bytes (~784 KB)

/**
 * Zero-leak WebGPU compute shader that unpacks packed `rgba8unorm` (`u32` per
 * pixel, 800 KB total) directly into ImageNet-normalized NCHW `float32`
 * `[1, 3, 448, 448]` on the GPU.
 *
 * Avoids BOTH iOS Safari WebGPU video-texture bugs:
 * - `importExternalTexture(video)` ignores portrait rotation metadata (90° sideways)
 * - `copyExternalImageToTexture(video)` leaks WebKit GPU Process IOSurfaces (~20-30s OOM)
 * While still eliminating the 200,704-pixel JS float loop and cutting CPU->GPU
 * upload bandwidth by 3x (800 KB vs 2.4 MB).
 */
const RGBA_TO_NCHW_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> rgbaBuf: array<u32>;
@group(0) @binding(1) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= ${PLANE_SIZE}u) {
    return;
  }
  let p = rgbaBuf[idx];
  let r = f32(p & 255u) * (4.3668122 / 255.0) - (0.485 * 4.3668122);
  let g = f32((p >> 8u) & 255u) * (4.4642854 / 255.0) - (0.456 * 4.4642854);
  let b = f32((p >> 16u) & 255u) * (4.4444447 / 255.0) - (0.406 * 4.4444447);
  outBuf[idx] = r;
  outBuf[${PLANE_SIZE}u + idx] = g;
  outBuf[${PLANE_SIZE * 2}u + idx] = b;
}
`;

export class GpuRgbaNormalizer {
  private readonly device: GPUDevice;
  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly rgbaBuffer: GPUBuffer;
  private cachedBindGroup: GPUBindGroup | null = null;
  private cachedOutBuf: GPUBuffer | null = null;
  private disposed = false;

  constructor(device: GPUDevice) {
    this.device = device;
    const module = device.createShaderModule({ code: RGBA_TO_NCHW_WGSL });
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    this.bindGroupLayout = this.pipeline.getBindGroupLayout(0);
    this.rgbaBuffer = device.createBuffer({
      size: RGBA_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Uploads 800 KB RGBA uint8 pixels and converts them on-GPU to normalized
   * NCHW float32 `[1, 3, 448, 448]` in `outGpuBuffer`. Zero per-frame GPU allocations.
   */
  uploadAndNormalize(rgba: Uint8ClampedArray, outGpuBuffer: GPUBuffer): boolean {
    if (this.disposed || rgba.byteLength < RGBA_BYTES) return false;
    try {
      this.device.queue.writeBuffer(
        this.rgbaBuffer,
        0,
        rgba.buffer,
        rgba.byteOffset,
        RGBA_BYTES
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
      pass.dispatchWorkgroups(Math.ceil(PLANE_SIZE / 256), 1, 1); // 784 workgroups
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
