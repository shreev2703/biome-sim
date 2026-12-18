import { bindGroup, shaderModule, type GpuContext } from '../core/gpu';
import noiseWgsl from '../shaders/noise.wgsl?raw';
import envWgsl from '../shaders/env.wgsl?raw';
import { Env, type Climate } from '../sim/climate';
import type { Fields } from '../sim/fields';
import { CAMERA_WGSL } from './camera';
import type { RenderContext } from './frame';
import atmosphereWgsl from './atmosphere.wgsl?raw';

const PREMULTIPLIED: GPUBlendState = {
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

/** Sky (drawn first), and clouds plus rain or snow (drawn last, blended). */
export class Atmosphere {
  showPrecipitation = true;
  drops = 24000;
  private readonly sky: GPURenderPipeline;
  private readonly clouds: GPURenderPipeline;
  private readonly precip: GPURenderPipeline;
  private readonly groups: GPUBindGroup[];

  constructor(gpu: GpuContext, ctx: RenderContext, fields: Fields, private readonly climate: Climate) {
    const module = shaderModule(gpu, 'atmosphere', CAMERA_WGSL, Env.wgsl, noiseWgsl, envWgsl, atmosphereWgsl);
    const make = (label: string, vs: string, fs: string, blend: GPUBlendState | undefined, depthCompare: GPUCompareFunction) =>
      gpu.device.createRenderPipeline({
        label,
        layout: 'auto',
        vertex: { module, entryPoint: vs },
        fragment: { module, entryPoint: fs, targets: [{ format: ctx.format, blend }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare },
        multisample: { count: ctx.samples },
      });
    this.sky = make('sky', 'skyVs', 'skyFs', undefined, 'less-equal');
    this.clouds = make('clouds', 'cloudVs', 'cloudFs', PREMULTIPLIED, 'less');
    this.precip = make('precipitation', 'dropVs', 'dropFs', PREMULTIPLIED, 'less');
    const shared = { 0: { buffer: ctx.camera }, 1: { buffer: ctx.env } };
    this.groups = [
      bindGroup(gpu, this.sky, shared, 'sky'),
      bindGroup(gpu, this.clouds, shared, 'clouds'),
      bindGroup(gpu, this.precip, { ...shared, 2: fields.height.createView() }, 'precipitation'),
    ];
  }

  /** Background: drawn after the opaque terrain so it only fills uncovered pixels. */
  readonly background = {
    draw: (pass: GPURenderPassEncoder) => {
      pass.setPipeline(this.sky);
      pass.setBindGroup(0, this.groups[0]);
      pass.draw(3);
    },
  };

  readonly overlay = {
    draw: (pass: GPURenderPassEncoder) => {
      const c = this.climate.clouds;
      if (!c.show) return;
      if (this.showPrecipitation) {
        pass.setPipeline(this.precip);
        pass.setBindGroup(0, this.groups[2]);
        pass.draw(6, this.drops);
      }
      pass.setPipeline(this.clouds);
      pass.setBindGroup(0, this.groups[1]);
      pass.draw(6, Math.max(1, Math.round(c.layers)));
    },
  };
}
