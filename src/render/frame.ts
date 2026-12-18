import { createUniform, type GpuContext } from '../core/gpu';
import { CAMERA_BYTES, packCamera, type ViewCamera } from './camera';
import type { Mat4 } from 'wgpu-matrix';

export const SAMPLES = 4;

/** What every renderer needs: the targets' format and the shared uniforms. */
export interface RenderContext {
  format: GPUTextureFormat;
  samples: number;
  camera: GPUBuffer;
  env: GPUBuffer;
}

export interface Drawable {
  /** Compute work before the render pass (culling, instance lists). */
  prepare?(encoder: GPUCommandEncoder): void;
  draw(pass: GPURenderPassEncoder): void;
}

/** Owns the MSAA targets and the camera uniform; draws opaque then blended layers. */
export class Frame {
  readonly ctx: RenderContext;
  freezeCulling = false;
  private readonly cameraData = new Float32Array(CAMERA_BYTES / 4);
  private frozen: Mat4 | null = null;
  private targets: { color: GPUTexture; depth: GPUTexture; w: number; h: number } | null = null;

  constructor(private readonly gpu: GpuContext, format: GPUTextureFormat, env: GPUBuffer) {
    this.ctx = { format, samples: SAMPLES, camera: createUniform(gpu, CAMERA_BYTES, 'camera'), env };
  }

  render(encoder: GPUCommandEncoder, target: GPUTexture, camera: ViewCamera, sky: number[], opaque: Drawable[], blended: Drawable[]) {
    const { width: w, height: h } = target;
    const viewProj = camera.viewProjection(w / h);
    if (!this.freezeCulling) this.frozen = null;
    else if (!this.frozen) this.frozen = viewProj;
    packCamera(this.cameraData, viewProj, camera.position, camera.fovY, h, this.frozen ?? viewProj);
    this.gpu.device.queue.writeBuffer(this.ctx.camera, 0, this.cameraData);

    for (const d of [...opaque, ...blended]) d.prepare?.(encoder);

    const t = this.ensureTargets(w, h);
    const pass = encoder.beginRenderPass({
      label: 'frame',
      colorAttachments: [{
        view: t.color.createView(),
        resolveTarget: target.createView(),
        clearValue: { r: sky[0], g: sky[1], b: sky[2], a: 1 },
        loadOp: 'clear',
        storeOp: 'discard',
      }],
      depthStencilAttachment: { view: t.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    for (const d of opaque) d.draw(pass);
    for (const d of blended) d.draw(pass);
    pass.end();
  }

  private ensureTargets(w: number, h: number) {
    if (this.targets && this.targets.w === w && this.targets.h === h) return this.targets;
    this.targets?.color.destroy();
    this.targets?.depth.destroy();
    const make = (format: GPUTextureFormat) =>
      this.gpu.device.createTexture({ size: [w, h], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.targets = { color: make(this.ctx.format), depth: make('depth24plus'), w, h };
    return this.targets;
  }
}
