import { bindGroup, shaderModule, type GpuContext } from '../core/gpu';
import noiseWgsl from '../shaders/noise.wgsl?raw';
import envWgsl from '../shaders/env.wgsl?raw';
import { Env } from '../sim/climate';
import type { Fields } from '../sim/fields';
import type { VegetationModule } from '../sim/vegetation/vegetation';
import { CAMERA_WGSL } from './camera';
import { LOOK_WGSL, LookParams, type Look } from './look';
import type { RenderContext } from './frame';
import terrainWgsl from './terrain.wgsl?raw';

const MAX_MESH = 1024;

/** Terrain, water and snow. */
export class TerrainRenderer {
  private readonly pipeline: GPURenderPipeline;
  private readonly groups = new Map<GPUTexture, GPUBindGroup>();
  private readonly vertexCount: number;

  constructor(
    private readonly gpu: GpuContext,
    ctx: RenderContext,
    private readonly fields: Fields,
    private readonly vegetation: VegetationModule,
    private readonly look: Look,
  ) {
    const n = fields.config.grid;
    const step = Math.max(1, Math.ceil(n / MAX_MESH));
    const quads = Math.floor((n - 1) / step);
    this.vertexCount = quads * quads * 6;
    const module = shaderModule(gpu, 'terrain', CAMERA_WGSL, Env.wgsl, LookParams.wgsl, noiseWgsl, envWgsl, LOOK_WGSL, terrainWgsl);
    this.pipeline = gpu.device.createRenderPipeline({
      label: 'terrain',
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: ctx.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      multisample: { count: ctx.samples },
    });
    this.ctx = ctx;
  }

  private readonly ctx: RenderContext;

  private group(): GPUBindGroup {
    const plants = this.vegetation.state;
    let g = this.groups.get(plants);
    if (!g) {
      const f = this.fields;
      g = bindGroup(this.gpu, this.pipeline, {
        0: { buffer: this.ctx.camera },
        1: { buffer: this.ctx.env },
        2: { buffer: this.look.uniform },
        3: f.height.createView(),
        4: f.water.createView(),
        5: f.moisture.createView(),
        6: f.snow.createView(),
        7: plants.createView(),
        8: f.rainMul.createView(),
        9: this.look.toneTexture.createView({ dimension: '2d-array' }),
        10: this.look.sampler,
        11: f.cover.createView(),
      }, 'terrain');
      this.groups.set(plants, g);
    }
    return g;
  }

  draw(pass: GPURenderPassEncoder) {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.group());
    pass.draw(this.vertexCount);
  }
}
