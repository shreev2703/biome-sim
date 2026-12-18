import { cellSize, type WorldConfig } from '../../core/config';
import { bindGroup, createGridTexture, createUniform, dispatchGrid, shaderModule, type GpuContext } from '../../core/gpu';
import type { Fields } from '../fields';
import { defineParams, type Values } from '../../core/params';
import type { SimModule } from '../module';
import noiseWgsl from '../../shaders/noise.wgsl?raw';
import erosionWgsl from './erosion.wgsl?raw';

export const ErosionParams = defineParams('ErosionParams', {
  dt: 'f32',          // sim seconds per tick (CFL-limited, see stepDt)
  cellSize: 'f32',    // world units per cell
  heightScale: 'f32', // world height of a normalized height of 1
  seaLevel: 'f32',
  rainRate: 'f32',    // water depth added per sim second at rain multiplier 1
  evaporation: 'f32', // share of water lost per sim second (Ke)
  pipeCoeff: 'f32',   // pipe flow speed (g * A / l folded together)
  capacity: 'f32',    // sediment capacity constant (Kc)
  pickup: 'f32',      // dissolving rate (Ks)
  deposit: 'f32',     // deposition rate (Kd)
  minSlope: 'f32',    // floor on sin(slope) so flat ground still erodes a little
  fullDepth: 'f32',   // water depth at which erosion reaches full strength
  slideRate: 'f32',   // thermal slippage rate (Kt)
  talus: 'f32',       // height difference between neighbors before material slides
  creep: 'f32',       // soil creep on every slope
  rootHold: 'f32',    // share of pickup stopped by full vegetation cover
  moistureTau: 'f32', // sim seconds for moisture to follow water
  moistureScale: 'f32',
  baseline: 'f32',    // weight of the terrain moisture baseline
  displayTau: 'f32',  // sim seconds for drawn water to follow the sim
  seed: 'u32',
});

/** User-tunable values; everything else in ErosionParams is derived from the config. */
export interface ErosionSettings {
  dt: number;
  rainRate: number;
  evaporation: number;
  pipeCoeff: number;
  capacity: number;
  pickup: number;
  deposit: number;
  minSlope: number;
  fullDepth: number;
  slideRate: number;
  talus: number;
  creep: number;
  rootHold: number;
  moistureTau: number;
  moistureScale: number;
  baseline: number;
}

/** Tuned at grid 512 over a 100-unit world; talus and creep are rescaled for other grids. */
export const DEFAULT_EROSION: Readonly<ErosionSettings> = {
  dt: 0.05,
  rainRate: 0.0003,
  evaporation: 0.03,
  pipeCoeff: 1.0,
  capacity: 0.001,
  pickup: 0.1,
  deposit: 0.5,
  minSlope: 0.05,
  fullDepth: 0.01,
  slideRate: 0.05,
  talus: 0.025,
  creep: 0.002,
  rootHold: 0.7,
  moistureTau: 2.0,
  moistureScale: 60,
  baseline: 0.75,
};

const REFERENCE_GRID = 512;
const DISPLAY_TAU = 4.0;

export class ErosionModule implements SimModule {
  readonly name = 'erosion';
  readonly settings: ErosionSettings = { ...DEFAULT_EROSION };
  /** When false, terrain is frozen; water keeps flowing. */
  eroding = true;

  private readonly state: GPUTexture[];
  private readonly flux: GPUTexture[];
  private readonly velocity: GPUTexture;
  private readonly wet: GPUTexture;
  private readonly uniform: GPUBuffer;
  private readonly uniformData = new ArrayBuffer(ErosionParams.byteSize);

  private readonly pipelines: Record<'generate' | 'flux' | 'water' | 'erode' | 'thermal' | 'publish', GPUComputePipeline>;
  private readonly groups: {
    generate: GPUBindGroup;
    flux: GPUBindGroup[];    // [stateSide * 2 + fluxSide]
    water: GPUBindGroup[];   // [stateSide * 2 + fluxSide]
    erode: GPUBindGroup[];   // [stateSide]
    thermal: GPUBindGroup[]; // [stateSide]
    publish: GPUBindGroup[]; // [stateSide]
  };
  private stateSide = 0;
  private fluxSide = 0;

  constructor(private readonly gpu: GpuContext, private readonly config: WorldConfig, fields: Fields) {
    const { device } = gpu;
    const n = config.grid;
    const STORAGE = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const tex = (format: GPUTextureFormat, label: string, usage = STORAGE) => createGridTexture(gpu, n, format, usage, label);

    this.state = [0, 1].map((i) => tex('rgba32float', `erosion.state${i}`, STORAGE | GPUTextureUsage.COPY_SRC));
    this.flux = [0, 1].map((i) => tex('rgba32float', `erosion.flux${i}`));
    this.velocity = tex('rg32float', 'erosion.velocity');
    this.wet = tex('r32float', 'erosion.wet');
    const { height, moisture, water, cover, rainMul, meltWater } = fields;

    this.uniform = createUniform(gpu, ErosionParams.byteSize, 'erosion.params');
    const module = shaderModule(gpu, 'erosion', ErosionParams.wgsl, noiseWgsl, erosionWgsl);
    const make = (entryPoint: string) =>
      device.createComputePipeline({ label: `erosion.${entryPoint}`, layout: 'auto', compute: { module, entryPoint } });
    this.pipelines = {
      generate: make('generate'),
      flux: make('flux'),
      water: make('water'),
      erode: make('erode'),
      thermal: make('thermal'),
      publish: make('publish'),
    };

    const u = { buffer: this.uniform };
    const v = (t: GPUTexture) => t.createView();
    const sides = [0, 1];
    const pairs = [0, 1, 2, 3].map((k) => [k >> 1, k & 1] as const);
    const p = this.pipelines;

    this.groups = {
      // Writes side 0 of state and flux; reads side 1 only for its dimensions.
      generate: bindGroup(gpu, p.generate, {
        0: u, 1: v(this.state[1]), 2: v(this.state[0]), 4: v(this.flux[0]), 6: v(this.velocity),
        9: v(height), 10: v(moisture), 11: v(this.wet), 12: v(water),
      }),
      flux: pairs.map(([s, f]) => bindGroup(gpu, p.flux, { 0: u, 1: v(this.state[s]), 3: v(this.flux[f]), 4: v(this.flux[1 - f]) })),
      water: pairs.map(([s, f]) => bindGroup(gpu, p.water, {
        0: u, 1: v(this.state[s]), 2: v(this.state[1 - s]), 3: v(this.flux[f]), 6: v(this.velocity), 8: v(rainMul), 13: v(meltWater),
      })),
      erode: sides.map((s) => bindGroup(gpu, p.erode, { 0: u, 1: v(this.state[s]), 2: v(this.state[1 - s]), 5: v(this.velocity), 7: v(cover) })),
      thermal: sides.map((s) => bindGroup(gpu, p.thermal, { 0: u, 1: v(this.state[s]), 2: v(this.state[1 - s]) })),
      publish: sides.map((s) => bindGroup(gpu, p.publish, {
        0: u, 1: v(this.state[s]), 9: v(height), 10: v(moisture), 11: v(this.wet), 12: v(water),
      })),
    };
  }

  /**
   * Sim seconds per tick. The pipe model is explicit: past cellSize / (2 sqrt(pipeCoeff))
   * water depth breaks into a checkerboard, so the step stays under that bound.
   */
  get stepDt(): number {
    return Math.min(this.settings.dt, (0.9 * cellSize(this.config)) / (2 * Math.sqrt(this.settings.pipeCoeff)));
  }

  /** The current state texture: r = bed, g = water, b = sediment. For probes and export. */
  get currentState(): GPUTexture {
    return this.state[this.stateSide];
  }

  reset(encoder: GPUCommandEncoder) {
    this.upload();
    const pass = encoder.beginComputePass({ label: 'erosion.generate' });
    dispatchGrid(pass, this.pipelines.generate, this.groups.generate, this.config.grid);
    pass.end();
    this.stateSide = 0;
    this.fluxSide = 0;
  }

  step(pass: GPUComputePassEncoder) {
    const n = this.config.grid;
    const g = this.groups;
    dispatchGrid(pass, this.pipelines.flux, g.flux[this.stateSide * 2 + this.fluxSide], n);
    this.fluxSide ^= 1;
    dispatchGrid(pass, this.pipelines.water, g.water[this.stateSide * 2 + this.fluxSide], n);
    this.stateSide ^= 1;
    if (this.eroding) {
      dispatchGrid(pass, this.pipelines.erode, g.erode[this.stateSide], n);
      this.stateSide ^= 1;
      dispatchGrid(pass, this.pipelines.thermal, g.thermal[this.stateSide], n);
      this.stateSide ^= 1;
    }
    dispatchGrid(pass, this.pipelines.publish, g.publish[this.stateSide], n);
  }

  /** Settings may change between batches of ticks, never within one. */
  beginBatch() {
    this.upload();
  }

  dispose() {
    for (const t of [...this.state, ...this.flux, this.velocity, this.wet]) {
      t.destroy();
    }
    this.uniform.destroy();
  }

  private upload() {
    const s = this.settings;
    const gridScale = REFERENCE_GRID / this.config.grid;
    const values: Values<typeof ErosionParams.fields> = {
      dt: this.stepDt,
      cellSize: cellSize(this.config),
      heightScale: this.config.heightScale,
      seaLevel: this.config.seaLevel,
      rainRate: s.rainRate,
      evaporation: s.evaporation,
      pipeCoeff: s.pipeCoeff,
      capacity: s.capacity,
      pickup: s.pickup,
      deposit: s.deposit,
      minSlope: s.minSlope,
      fullDepth: s.fullDepth,
      slideRate: s.slideRate,
      // Same slope limit and smoothing in world units at any grid resolution.
      talus: s.talus * gridScale,
      creep: s.creep / (gridScale * gridScale),
      rootHold: s.rootHold,
      moistureTau: s.moistureTau,
      moistureScale: s.moistureScale,
      baseline: s.baseline,
      displayTau: DISPLAY_TAU,
      seed: this.config.seed,
    };
    this.gpu.device.queue.writeBuffer(this.uniform, 0, ErosionParams.pack(values, this.uniformData));
  }

}
