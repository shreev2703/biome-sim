import type { WorldConfig } from '../../core/config';
import { bindGroup, createUniform, dispatchGrid, shaderModule, type GpuContext } from '../../core/gpu';
import { defineParams } from '../../core/params';
import noiseWgsl from '../../shaders/noise.wgsl?raw';
import envWgsl from '../../shaders/env.wgsl?raw';
import { Env, type Climate } from '../climate';
import type { Fields } from '../fields';
import { TICK_WGSL, type SimModule } from '../module';
import weatherWgsl from './weather.wgsl?raw';

export const WeatherParams = defineParams('WeatherParams', {
  melt: 'f32',    // snow melt per degree above zero, per sim second
  maxSnow: 'f32', // deepest snow pack, as water depth
  snowOn: 'u32',
  _pad: 'u32',
});

/** Rain under the clouds and the snow pack, every tick. */
export class WeatherModule implements SimModule {
  readonly name = 'weather';
  enabled = true;
  readonly settings = { melt: 0.00025, maxSnow: 0.02, snow: true };

  private readonly pipeline: GPUComputePipeline;
  private readonly group: GPUBindGroup;
  private readonly uniform: GPUBuffer;

  constructor(private readonly gpu: GpuContext, private readonly config: WorldConfig, private readonly fields: Fields, climate: Climate, tickBuffer: GPUBuffer) {
    this.uniform = createUniform(gpu, WeatherParams.byteSize, 'weather.params');
    const module = shaderModule(gpu, 'weather', Env.wgsl, TICK_WGSL, WeatherParams.wgsl, noiseWgsl, envWgsl, weatherWgsl);
    this.pipeline = gpu.device.createComputePipeline({ label: 'weather', layout: 'auto', compute: { module, entryPoint: 'main' } });
    this.group = bindGroup(gpu, this.pipeline, {
      0: { buffer: climate.uniform },
      1: { buffer: tickBuffer },
      2: { buffer: this.uniform },
      3: fields.height.createView(),
      4: fields.snow.createView(),
      5: fields.rainMul.createView(),
      6: fields.meltWater.createView(),
    });
  }

  reset() {
    const n = this.config.grid;
    this.gpu.device.queue.writeTexture({ texture: this.fields.snow }, new Float32Array(n * n), { bytesPerRow: n * 4 }, [n, n]);
  }

  beginBatch() {
    const s = this.settings;
    this.gpu.device.queue.writeBuffer(this.uniform, 0, WeatherParams.pack({ melt: s.melt, maxSnow: s.maxSnow, snowOn: s.snow ? 1 : 0, _pad: 0 }));
  }

  step(pass: GPUComputePassEncoder) {
    dispatchGrid(pass, this.pipeline, this.group, this.config.grid);
  }

  dispose() {
    this.uniform.destroy();
  }
}
