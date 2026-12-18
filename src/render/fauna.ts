import { bindGroup, createUniform, shaderModule, type GpuContext } from '../core/gpu';
import noiseWgsl from '../shaders/noise.wgsl?raw';
import envWgsl from '../shaders/env.wgsl?raw';
import { Env } from '../sim/climate';
import type { Fields } from '../sim/fields';
import type { FaunaModule } from '../sim/fauna/fauna';
import { CAMERA_WGSL } from './camera';
import type { Drawable, RenderContext } from './frame';
import type { Look } from './look';
import faunaWgsl from './fauna.wgsl?raw';

export const COLOR_BY = ['kind', 'lineage', 'energy', 'generation'] as const;

/** Grazers and predators drawn from the agent buffer, no CPU round trip. */
export class FaunaRenderer implements Drawable {
  colorBy: (typeof COLOR_BY)[number] = 'kind';
  scale = 1;
  selected = -1;
  private readonly pipeline: GPURenderPipeline;
  private readonly group: GPUBindGroup;
  private readonly uniform: GPUBuffer;

  constructor(private readonly gpu: GpuContext, ctx: RenderContext, fields: Fields, private readonly fauna: FaunaModule, private readonly look: Look) {
    const module = shaderModule(gpu, 'fauna.draw', CAMERA_WGSL, Env.wgsl, noiseWgsl, envWgsl, faunaWgsl);
    this.pipeline = gpu.device.createRenderPipeline({
      label: 'fauna.draw',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: ctx.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: ctx.samples },
    });
    this.uniform = createUniform(gpu, 16, 'fauna.look');
    this.group = bindGroup(gpu, this.pipeline, {
      0: { buffer: ctx.camera },
      1: { buffer: ctx.env },
      2: { buffer: this.uniform },
      3: { buffer: fauna.agents },
      4: { buffer: fauna.alive },
      5: fields.height.createView(),
    }, 'fauna.draw');
  }

  draw(pass: GPURenderPassEncoder) {
    if (!this.look.showFauna || !this.fauna.enabled) return;
    const u = new ArrayBuffer(16);
    new Uint32Array(u).set([COLOR_BY.indexOf(this.colorBy), 0, this.selected < 0 ? 0xffffffff : this.selected, 0]);
    new Float32Array(u)[1] = this.scale;
    this.gpu.device.queue.writeBuffer(this.uniform, 0, u);
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group);
    pass.draw(48, this.fauna.capacity);
  }
}
