import { CropRoi } from './roi';

const GLR_SIZE = 448;
const PLANE_SIZE = GLR_SIZE * GLR_SIZE; // 200,704

/**
 * Zero-copy WebGPU compute shader that samples an HTMLVideoElement directly via
 * `GPUExternalTexture` (Apple Metal / D3D12 / Vulkan hardware video surface),
 * performs bilinear ROI cropping with black constant padding, applies ImageNet
 * normalization, and writes NCHW float32 `[1, 3, 448, 448]` directly into the
 * ONNX Runtime WebGPU input GPUBuffer — eliminating `2D Canvas`, `getImageData`,
 * JS pixel loops, and 2.4 MB CPU->GPU uploads every frame.
 */
const CROP_NORMALIZE_WGSL = /* wgsl */ `
@group(0) @binding(0) var videoTex: texture_external;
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
    rgb = textureSampleBaseClampToEdge(videoTex, samp, vec2<f32>(u, v)).rgb;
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
   * Dispatches zero-copy GPU crop + ImageNet normalize from `video` directly
   * into `outGpuBuffer` (`float32 [1, 3, 448, 448]`). Returns `true` if
   * `importExternalTexture` succeeded, or `false` to fall back to CPU upload.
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
      const extTex = this.device.importExternalTexture({ source: video });

      // Map ROI destination pixel center (x + 0.5, y + 0.5) to normalized video UV [0..1]
      const invW = 1 / srcWidth;
      const invH = 1 / srcHeight;
      this.paramData[0] = roi.source.x * invW;
      this.paramData[1] = roi.source.y * invH;
      this.paramData[2] = (roi.source.width / GLR_SIZE) * invW;
      this.paramData[3] = (roi.source.height / GLR_SIZE) * invH;
      this.device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);

      const bindGroup = this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: extTex },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: { buffer: this.paramBuffer } },
          { binding: 3, resource: { buffer: outGpuBuffer } },
        ],
      });

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bindGroup);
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
    this.paramBuffer.destroy();
  }
}
