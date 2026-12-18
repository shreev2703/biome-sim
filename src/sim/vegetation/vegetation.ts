import type { WorldConfig } from '../../core/config';
import { bindGroup, createStorage, createUniform, dispatchGrid, shaderModule, type GpuContext } from '../../core/gpu';
import { defineParams } from '../../core/params';
import noiseWgsl from '../../shaders/noise.wgsl?raw';
import envWgsl from '../../shaders/env.wgsl?raw';
import { Env, type Climate } from '../climate';
import type { Fields } from '../fields';
import { TICK_WGSL, type SimModule } from '../module';
import plantsLibWgsl from './plants_lib.wgsl?raw';
import vegetationWgsl from './vegetation.wgsl?raw';

export const MAX_SPECIES = 8;
/** alive, seeded, sprouted, stressed, crowded, aged, eaten */
export const EVENT_KINDS = 7;
export const EVENT_NAMES = ['alive', 'seeded', 'sprouted', 'stressed', 'crowded', 'aged', 'eaten'] as const;

export const VegParams = defineParams('VegParams', {
  speciesCount: 'u32',
  lifespan: 'u32',
  mortality: 'f32',
  spawnRate: 'f32',
  dieBack: 'f32',  // degrees added to every cold limit
  sprout: 'f32',   // degrees above that before seeds sprout
  seedDrift: 'f32', // cells a seed can blow per unit of wind strength
  interval: 'u32', // ticks per vegetation step
  mode: 'u32',     // 0 seeds the map from scratch, 1 steps
  seed: 'u32',
  _a: 'u32',
  _b: 'u32',
});

export interface SpeciesNiche {
  name: string;
  height: [number, number];
  moisture: [number, number];
  slopeMax: number;
  softness: number;
  cold: number;
  hardy: number;
  thirst: number;
  crowd: number;
  forage: number;
}

export const DEFAULT_SPECIES: SpeciesNiche[] = [
  { name: 'meadow rose', height: [0.06, 0.4], moisture: [0.5, 1.0], slopeMax: 0.45, softness: 0.1, cold: 4, hardy: 0, thirst: 0.05, crowd: 3, forage: 1.0 },
  { name: 'dune poppy', height: [0.05, 0.4], moisture: [0.0, 0.45], slopeMax: 0.5, softness: 0.1, cold: 3, hardy: 0.8, thirst: 0.02, crowd: 2, forage: 0.7 },
  { name: 'hill aster', height: [0.35, 0.7], moisture: [0.3, 1.0], slopeMax: 0.6, softness: 0.08, cold: 0, hardy: 0.9, thirst: 0.04, crowd: 3, forage: 0.9 },
  { name: 'alpine daisy', height: [0.6, 0.9], moisture: [0.0, 0.7], slopeMax: 0.7, softness: 0.08, cold: -4, hardy: 0.98, thirst: 0.01, crowd: 3, forage: 0.6 },
  { name: 'marsh marigold', height: [0.05, 0.25], moisture: [0.7, 1.0], slopeMax: 0.3, softness: 0.06, cold: 5, hardy: 0.4, thirst: 0.06, crowd: 4, forage: 1.2 },
  { name: 'bluebell', height: [0.15, 0.5], moisture: [0.55, 0.95], slopeMax: 0.55, softness: 0.08, cold: 2, hardy: 0.6, thirst: 0.04, crowd: 3, forage: 0.9 },
  { name: 'heather', height: [0.3, 0.75], moisture: [0.1, 0.55], slopeMax: 0.65, softness: 0.1, cold: -2, hardy: 0.95, thirst: 0.02, crowd: 4, forage: 0.5 },
  { name: 'clover', height: [0.08, 0.45], moisture: [0.35, 0.8], slopeMax: 0.4, softness: 0.1, cold: 1, hardy: 0.7, thirst: 0.03, crowd: 5, forage: 1.4 },
];

const SPECIES_BYTES = 48; // Species in plants_lib.wgsl

/** Plant ecosystem: one plant per cell, stepped every `interval` ticks. */
export class VegetationModule implements SimModule {
  readonly name = 'vegetation';
  enabled = true;
  readonly species: SpeciesNiche[] = DEFAULT_SPECIES.map((s) => structuredClone(s));
  readonly settings = {
    speciesCount: 4,
    spawnRate: 0.5,
    mortality: 0.04,
    lifespan: 80,
    dieBack: 0,
    sprout: 2,
    stepsPerSecond: 10,
  };
  /** Plant cells (rgba16uint); `state` is the latest. */
  readonly states: GPUTexture[];
  readonly speciesBuffer: GPUBuffer;
  readonly paramsBuffer: GPUBuffer;
  /** Per-species event counts from the last step, EVENT_KINDS per species. */
  readonly events: GPUBuffer;
  /** Vegetation steps run since reset. */
  stepCount = 0;

  private side = 0;
  private readonly main: GPUComputePipeline;
  private readonly clear: GPUComputePipeline;
  private readonly groups: GPUBindGroup[];
  private readonly clearGroup: GPUBindGroup;

  constructor(private readonly gpu: GpuContext, private readonly config: WorldConfig, fields: Fields, climate: Climate, tickBuffer: GPUBuffer) {
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    this.states = [0, 1].map((i) => gpu.device.createTexture({ label: `vegetation.state${i}`, size: [config.grid, config.grid], format: 'rgba16uint', usage }));
    this.speciesBuffer = createStorage(gpu, SPECIES_BYTES * MAX_SPECIES, 'vegetation.species');
    this.paramsBuffer = createUniform(gpu, VegParams.byteSize, 'vegetation.params');
    this.events = createStorage(gpu, MAX_SPECIES * EVENT_KINDS * 4, 'vegetation.events');

    const prelude = `const EVENT_KINDS = ${EVENT_KINDS}u;\n`;
    const module = shaderModule(gpu, 'vegetation', Env.wgsl, TICK_WGSL, VegParams.wgsl, prelude, noiseWgsl, envWgsl, plantsLibWgsl, vegetationWgsl);
    const make = (entryPoint: string) => gpu.device.createComputePipeline({ label: `vegetation.${entryPoint}`, layout: 'auto', compute: { module, entryPoint } });
    this.main = make('main');
    this.clear = make('clearEvents');

    this.groups = [0, 1].map((s) => bindGroup(gpu, this.main, {
      0: { buffer: climate.uniform },
      1: { buffer: tickBuffer },
      2: { buffer: this.paramsBuffer },
      3: { buffer: this.speciesBuffer },
      4: fields.height.createView(),
      5: fields.moisture.createView(),
      6: fields.snow.createView(),
      7: this.states[s].createView(),
      8: this.states[1 - s].createView(),
      9: fields.cover.createView(),
      10: { buffer: fields.grazing },
      11: { buffer: this.events },
    }));
    this.clearGroup = bindGroup(gpu, this.clear, { 11: { buffer: this.events } });
    this.uploadSpecies();
  }

  /** The latest plant state texture. */
  get state(): GPUTexture {
    return this.states[this.side];
  }

  get interval(): number {
    return Math.max(1, Math.round(this.config.ticksPerSecond / this.settings.stepsPerSecond));
  }

  uploadSpecies() {
    const data = new Float32Array((SPECIES_BYTES / 4) * MAX_SPECIES);
    this.species.forEach((s, i) => {
      data.set([...s.height, ...s.moisture, s.slopeMax, s.softness, s.cold, s.hardy, s.thirst, s.crowd, s.forage, 0], i * (SPECIES_BYTES / 4));
    });
    this.gpu.device.queue.writeBuffer(this.speciesBuffer, 0, data);
  }

  private uploadParams(mode: number) {
    const s = this.settings;
    this.gpu.device.queue.writeBuffer(this.paramsBuffer, 0, VegParams.pack({
      speciesCount: Math.min(MAX_SPECIES, Math.max(1, Math.round(s.speciesCount))),
      lifespan: Math.max(5, Math.round(s.lifespan)),
      mortality: s.mortality,
      spawnRate: s.spawnRate,
      dieBack: s.dieBack,
      sprout: s.sprout,
      seedDrift: (4 * this.config.grid) / 512,
      interval: this.interval,
      mode,
      seed: this.config.seed,
      _a: 0,
      _b: 0,
    }));
  }

  /** Seeds the map; needs height and moisture, so it runs after erosion's reset. */
  reset(encoder: GPUCommandEncoder) {
    this.uploadParams(0);
    this.side = 0;
    this.stepCount = 0;
    const pass = encoder.beginComputePass({ label: 'vegetation.seed' });
    pass.setPipeline(this.clear);
    pass.setBindGroup(0, this.clearGroup);
    pass.dispatchWorkgroups(Math.ceil((MAX_SPECIES * EVENT_KINDS) / 64));
    dispatchGrid(pass, this.main, this.groups[0], this.config.grid);
    pass.end();
    this.side = 1;
  }

  beginBatch() {
    this.uploadParams(1);
  }

  step(pass: GPUComputePassEncoder, tick: number) {
    if (tick % this.interval !== 0) return;
    pass.setPipeline(this.clear);
    pass.setBindGroup(0, this.clearGroup);
    pass.dispatchWorkgroups(Math.ceil((MAX_SPECIES * EVENT_KINDS) / 64));
    dispatchGrid(pass, this.main, this.groups[this.side], this.config.grid);
    this.side ^= 1;
    this.stepCount++;
  }

  dispose() {
    for (const t of this.states) t.destroy();
    this.speciesBuffer.destroy();
    this.paramsBuffer.destroy();
    this.events.destroy();
  }
}
