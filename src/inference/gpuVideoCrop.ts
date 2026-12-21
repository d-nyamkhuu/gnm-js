import { CropRoi } from './roi';

const GLR_SIZE = 448;
const PLANE_SIZE = GLR_SIZE * GLR_SIZE; // 200,704

/**
 * Zero-copy GPU video crop + ImageNet normalization compute shader using a
 * reusable `texture_2d<f32>` populated via `queue.copyExternalImageToTexture`.
 *
 * Unlike `importExternalTexture`, `copyExternalImageToTexture` respects iOS
 * Safari's portrait camera orientation metadata (preventing 90-degree rotated
 * frames) while staying 100% on the GPU (no `2D Canvas` or `getImageData`).
 */
const CROP_NORMALIZE_WGSL = /* wgsl */ `
@group(0) @binding(0) var videoTex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> params: vec4<f32>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= 448u || gid.y >= 448u) {
    return;
  }
  let u = params.x + (f32(gid.x) + 0.5) * params.z;
  let v = params.y + (f32(gid.y) + 0.5) * params.w;
  var rgb = vec3<f32>(0.0, 0.0, 0.0);
  if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
    rgb = textureSampleLevel(videoTex, samp, vec2<f32>(u, v), 0.0).rgb;
  }
  let idx = gid.y * 448u + gid.x;
  outBuf[idx] = (rgb.r - 0.485) * 4.3668122;
  outBuf[${PLANE_SIZE}u + idx] = (rgb.g - 0.456) * 4.4642854;
  outBuf[${PLANE_SIZE * 2}u + idx] = (rgb.b - 0.406) * 4.4444447;
}
`;

export class GpuVideoCropper {
  private readonly device: GPUDevice;
  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;
  private readonly paramBuffer: GPUBuffer;
  private readonly paramData = new Float32Array(4);

  private videoTex: GPUTexture | null = null;
  private videoTexW = 0;
  private videoTexH = 0;
  private cachedBindGroup: GPUBindGroup | null = null;
  private cachedOutBuf: GPUBuffer | null = null;
  private disposed = false;

  constructor(device: GPUDevice) {
    this.device = device;
    const module = device.createShaderModule({ code: CROP_NORMALIZE_WGSL });
    this.pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    this.bindGroupLayout = this.pipeline.getBindGroupLayout(0);
    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.paramBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Copies `video` to a reusable upright GPU texture via `copyExternalImageToTexture`
   * and dispatches the crop+normalize shader directly into `outGpuBuffer`.
   */
  cropVideoToBuffer(
    video: HTMLVideoElement,
    srcWidth: number,
    srcHeight: number,
    roi: CropRoi,
    outGpuBuffer: GPUBuffer
  ): boolean {
    if (this.disposed || srcWidth <= 0 || srcHeight <= 0) return false;
    try {
      if (!this.videoTex || this.videoTexW !== srcWidth || this.videoTexH !== srcHeight) {
        this.videoTex?.destroy();
        this.videoTex = this.device.createTexture({
          size: [srcWidth, srcHeight, 1],
          format: 'rgba8unorm',
          usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_DST |
            GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.videoTexW = srcWidth;
        this.videoTexH = srcHeight;
        this.cachedBindGroup = null;
      }

      this.device.queue.copyExternalImageToTexture(
        { source: video, flipY: false },
        { texture: this.videoTex },
        [srcWidth, srcHeight]
      );

      const invW = 1 / srcWidth;
      const invH = 1 / srcHeight;
      this.paramData[0] = roi.source.x * invW;
      this.paramData[1] = roi.source.y * invH;
      this.paramData[2] = (roi.source.width / GLR_SIZE) * invW;
      this.paramData[3] = (roi.source.height / GLR_SIZE) * invH;
      this.device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);

      if (!this.cachedBindGroup || this.cachedOutBuf !== outGpuBuffer) {
        this.cachedOutBuf = outGpuBuffer;
        this.cachedBindGroup = this.device.createBindGroup({
          layout: this.bindGroupLayout,
          entries: [
            { binding: 0, resource: this.videoTex.createView() },
            { binding: 1, resource: this.sampler },
            { binding: 2, resource: { buffer: this.paramBuffer } },
            { binding: 3, resource: { buffer: outGpuBuffer } },
          ],
        });
      }

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.cachedBindGroup);
      pass.dispatchWorkgroups(28, 28, 1); // 28 * 16 = 448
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
    this.videoTex?.destroy();
    this.videoTex = null;
    this.cachedBindGroup = null;
    this.paramBuffer.destroy();
  }
}
