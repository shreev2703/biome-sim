import type { WorldConfig } from '../../core/config';
import { bindGroup, createStorage, createUniform, shaderModule, type GpuContext } from '../../core/gpu';
import { defineParams } from '../../core/params';
import noiseWgsl from '../../shaders/noise.wgsl?raw';
import envWgsl from '../../shaders/env.wgsl?raw';
import { Env, type Climate } from '../climate';
import type { Fields } from '../fields';
import { TICK_WGSL, type SimModule } from '../module';
import type { VegetationModule } from '../vegetation/vegetation';
import faunaWgsl from './fauna.wgsl?raw';

export const AGENT_BYTES = 48;
export const STATS_BYTES = 64;
/** Floats per brain slot: 195 genome + 40 plastic, padded. */
export const BRAIN_STRIDE = 236;
export const KIND_NAMES = ['grazers', 'predators'] as const;

export const FaunaParams = defineParams('FaunaParams', {
  seed: 'u32',
  buckets: 'u32',
  learning: 'u32',
  initialGrazers: 'u32',
  initialPredators: 'u32',
  _a: 'u32',
  senseRadius: 'f32',
  attackRadius: 'f32',
  maxWade: 'f32',
  maxClimb: 'f32',
  maxTurn: 'f32',
  coldCost: 'f32',
  plantGain: 'f32',
  preyGain: 'f32',
  rewardScale: 'f32',
  learnRate: 'f32',
  breedEnergy: 'f32',
  breedCost: 'f32',
  mutationRate: 'f32',
  mutationSize: 'f32',
  huntSuccess: 'f32',
  _b: 'f32',
  immigrants: 'vec2f', // founders to add this batch [grazers, predators]
  maxStep: 'vec2f',  // world units per tick, [grazer, predator]
  basal: 'vec2f',    // energy per tick at rest
  moveCost: 'vec2f', // extra energy per tick at full speed
  maxAge: 'vec2f',   // ticks
  matureAge: 'vec2f',
  maxPopulation: 'vec2f',
  forageA: 'vec4f',  // energy value of plant species 0..3
  forageB: 'vec4f',  // and 4..7
});

/** Tunables in real-time units at speed 1; converted to per-tick values on upload. */
export interface FaunaSettings {
  initialGrazers: number;
  initialPredators: number;
  grazerSpeed: number;   // world units per second
  predatorSpeed: number;
  grazerMass: number;    // relative body mass; metabolism ~ mass^0.75
  predatorMass: number;
  metabolism: number;    // energy per second at mass 1 at rest
  moveCost: number;      // extra energy per second at full speed, mass 1
  coldCost: number;      // extra metabolism share in the cold
  plantGain: number;     // energy per unit of forage eaten
  preyGain: number;      // energy per grazer caught
  grazerLifespan: number; // seconds
  predatorLifespan: number;
  maturity: number;      // seconds before breeding, grazers (predators x1.5)
  breedEnergy: number;
  breedCost: number;
  senseRadius: number;   // world units
  attackRadius: number;
  maxGrazers: number;
  maxPredators: number;
  mutationRate: number;  // chance per weight
  mutationSize: number;  // standard deviation
  huntSuccess: number;   // chance a strike in range lands
  immigration: boolean;  // founders arrive when a kind falls below its floor
  minGrazers: number;
  minPredators: number;
  learning: boolean;     // lifetime Hebbian learning
  learnRate: number;
  rewardScale: number;
}

export const DEFAULT_FAUNA: Readonly<FaunaSettings> = {
  initialGrazers: 2500,
  initialPredators: 80,
  grazerSpeed: 3,
  predatorSpeed: 3.6,
  grazerMass: 1,
  predatorMass: 2.2,
  metabolism: 0.035,
  moveCost: 0.03,
  coldCost: 0.8,
  plantGain: 0.15,
  preyGain: 0.4,
  grazerLifespan: 70,
  predatorLifespan: 110,
  maturity: 6,
  breedEnergy: 0.8,
  breedCost: 0.12,
  senseRadius: 3,
  attackRadius: 0.45,
  maxGrazers: 20000,
  maxPredators: 1200,
  mutationRate: 0.08,
  mutationSize: 0.25,
  huntSuccess: 0.25,
  immigration: true,
  minGrazers: 60,
  minPredators: 10,
  learning: true,
  learnRate: 0.05,
  rewardScale: 20,
};

type Entry = 'hashClear' | 'hashCount' | 'hashScan' | 'hashScatter' | 'update' | 'settle' | 'breed' | 'seed' | 'immigrate';

// Bindings each entry point uses; 'auto' layouts accept exactly these.
const USES: Record<Entry, number[]> = {
  hashClear: [2, 6, 12],
  hashCount: [0, 2, 3, 4, 6, 9, 12],
  hashScan: [2, 6, 7],
  hashScatter: [0, 2, 3, 4, 7, 8, 9],
  update: [0, 1, 2, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16],
  settle: [3, 4, 10, 11],
  breed: [1, 2, 3, 4, 5, 10, 11, 12],
  seed: [0, 1, 2, 3, 4, 5, 10, 14, 15],
  immigrate: [0, 1, 2, 3, 4, 5, 10, 11, 14, 15],
};

/** Grazers and predators with evolving, learning brains. */
export class FaunaModule implements SimModule {
  readonly name = 'fauna';
  enabled = true;
  readonly settings: FaunaSettings = { ...DEFAULT_FAUNA };
  readonly capacity: number;
  readonly buckets = 32;
  readonly agents: GPUBuffer;
  readonly alive: GPUBuffer;
  readonly brains: GPUBuffer;
  readonly stats: GPUBuffer;

  private readonly uniform: GPUBuffer;
  private readonly freeHead: GPUBuffer;
  private readonly pipelines = {} as Record<Entry, GPUComputePipeline>;
  private groups = {} as Record<Entry, GPUBindGroup>;
  private readonly groupCache = new Map<GPUTexture, Record<Entry, GPUBindGroup>>();
  private readonly owned: GPUBuffer[];

  constructor(
    private readonly gpu: GpuContext,
    private readonly config: WorldConfig,
    fields: Fields,
    climate: Climate,
    tickBuffer: GPUBuffer,
    private readonly vegetation: VegetationModule,
    capacity = 32768,
  ) {
    this.capacity = capacity;
    const nb = this.buckets * this.buckets;
    this.agents = createStorage(gpu, capacity * AGENT_BYTES, 'fauna.agents', GPUBufferUsage.VERTEX);
    this.alive = createStorage(gpu, capacity * 4, 'fauna.alive');
    this.brains = createStorage(gpu, capacity * BRAIN_STRIDE * 4, 'fauna.brains');
    this.stats = createStorage(gpu, STATS_BYTES, 'fauna.stats');
    this.freeHead = createStorage(gpu, 16, 'fauna.freeHead');
    const bucketCount = createStorage(gpu, nb * 4, 'fauna.bucketCount');
    const bucketStart = createStorage(gpu, (nb + 1) * 4, 'fauna.bucketStart');
    const sorted = createStorage(gpu, capacity * 4, 'fauna.sorted');
    const slotInBucket = createStorage(gpu, capacity * 4, 'fauna.slotInBucket');
    const freeList = createStorage(gpu, capacity * 4, 'fauna.freeList');
    this.uniform = createUniform(gpu, FaunaParams.byteSize, 'fauna.params');
    this.owned = [this.agents, this.alive, this.brains, this.stats, this.freeHead, bucketCount, bucketStart, sorted, slotInBucket, freeList, this.uniform];

    const prelude = `const BRAIN_STRIDE = ${BRAIN_STRIDE}u;\n`;
    const module = shaderModule(gpu, 'fauna', Env.wgsl, TICK_WGSL, FaunaParams.wgsl, prelude, noiseWgsl, envWgsl, faunaWgsl);

    const resources: Record<number, () => GPUBindingResource> = {
      0: () => ({ buffer: climate.uniform }),
      1: () => ({ buffer: tickBuffer }),
      2: () => ({ buffer: this.uniform }),
      3: () => ({ buffer: this.agents }),
      4: () => ({ buffer: this.alive }),
      5: () => ({ buffer: this.brains }),
      6: () => ({ buffer: bucketCount }),
      7: () => ({ buffer: bucketStart }),
      8: () => ({ buffer: sorted }),
      9: () => ({ buffer: slotInBucket }),
      10: () => ({ buffer: freeList }),
      11: () => ({ buffer: this.freeHead }),
      12: () => ({ buffer: this.stats }),
      13: () => ({ buffer: fields.grazing }),
      14: () => fields.height.createView(),
      15: () => fields.water.createView(),
    };
    for (const entry of Object.keys(USES) as Entry[]) {
      this.pipelines[entry] = gpu.device.createComputePipeline({ label: `fauna.${entry}`, layout: 'auto', compute: { module, entryPoint: entry } });
    }
    // The plant texture ping-pongs, so the update group is rebuilt to follow it.
    this.makeGroups = () => {
      const plants = vegetation.state;
      let set = this.groupCache.get(plants);
      if (!set) {
        set = {} as Record<Entry, GPUBindGroup>;
        for (const entry of Object.keys(USES) as Entry[]) {
          const map: Record<number, GPUBindingResource> = {};
          for (const b of USES[entry]) map[b] = b === 16 ? plants.createView() : resources[b]();
          set[entry] = bindGroup(gpu, this.pipelines[entry], map, `fauna.${entry}`);
        }
        this.groupCache.set(plants, set);
      }
      this.groups = set;
    };
  }

  private readonly makeGroups: () => void;
  private boundPlants: GPUTexture | null = null;

  private upload() {
    const s = this.settings;
    const tps = this.config.ticksPerSecond;
    const masses = [s.grazerMass, s.predatorMass];
    const kleiber = masses.map((m) => m ** 0.75);
    const forage = this.vegetation.species.map((sp) => sp.forage);
    while (forage.length < 8) forage.push(0);
    this.gpu.device.queue.writeBuffer(this.uniform, 0, FaunaParams.pack({
      seed: this.config.seed,
      buckets: this.buckets,
      learning: s.learning ? 1 : 0,
      initialGrazers: Math.round(s.initialGrazers),
      initialPredators: Math.round(s.initialPredators),
      _a: 0,
      senseRadius: Math.min(s.senseRadius, this.config.worldSize / this.buckets),
      attackRadius: s.attackRadius,
      maxWade: 0.012,
      maxClimb: 2.5,
      maxTurn: 0.25,
      coldCost: s.coldCost,
      plantGain: s.plantGain,
      preyGain: s.preyGain,
      rewardScale: s.rewardScale,
      learnRate: s.learnRate,
      breedEnergy: s.breedEnergy,
      breedCost: s.breedCost,
      mutationRate: s.mutationRate,
      mutationSize: s.mutationSize,
      huntSuccess: s.huntSuccess,
      _b: 0,
      immigrants: this.immigrants,
      maxStep: [s.grazerSpeed / tps, s.predatorSpeed / tps],
      basal: kleiber.map((k) => (s.metabolism * k) / tps),
      moveCost: kleiber.map((k) => (s.moveCost * k) / tps),
      maxAge: [s.grazerLifespan * tps, s.predatorLifespan * tps],
      matureAge: [s.maturity * tps, s.maturity * 2 * tps],
      maxPopulation: [s.maxGrazers, s.maxPredators],
      forageA: forage.slice(0, 4),
      forageB: forage.slice(4, 8),
    }));
  }

  /** Places the initial population; needs terrain and water, so it runs after erosion. */
  reset(encoder: GPUCommandEncoder) {
    this.upload();
    this.ensureGroups();
    const total = Math.min(this.capacity, Math.round(this.settings.initialGrazers + this.settings.initialPredators));
    this.gpu.device.queue.writeBuffer(this.freeHead, 0, new Int32Array([this.capacity - total, 0, 0, 0]));
    this.gpu.device.queue.writeBuffer(this.stats, 0, new Uint32Array(STATS_BYTES / 4));
    const pass = encoder.beginComputePass({ label: 'fauna.seed' });
    this.dispatch(pass, 'seed', this.capacity / 64);
    pass.end();
  }

  beginBatch() {
    this.upload();
    this.immigrating = this.immigrants[0] + this.immigrants[1] > 0;
  }

  private immigrants: [number, number] = [0, 0];
  private immigrating = false;
  private lastImmigration = -Infinity;

  /**
   * Given the latest census, lets founders arrive for a kind below its floor (at most
   * every two seconds, since the census lags the GPU). A minimum population as in
   * Polyworld (Yaeger 1994) keeps a run from ending in extinction.
   */
  immigrate(alive: [number, number], now: number) {
    const s = this.settings;
    if (!s.immigration || !this.enabled || now - this.lastImmigration < 2) return;
    const want: [number, number] = [
      alive[0] < s.minGrazers ? Math.round(s.minGrazers - alive[0]) : 0,
      alive[1] < s.minPredators ? Math.round(s.minPredators - alive[1]) : 0,
    ];
    if (want[0] + want[1] === 0) return;
    this.immigrants = want;
    this.lastImmigration = now;
  }

  step(pass: GPUComputePassEncoder) {
    this.ensureGroups();
    const cap = this.capacity;
    this.dispatch(pass, 'hashClear', (this.buckets * this.buckets) / 256);
    this.dispatch(pass, 'hashCount', cap / 256);
    this.dispatch(pass, 'hashScan', 1);
    this.dispatch(pass, 'hashScatter', cap / 256);
    this.dispatch(pass, 'update', cap / 64);
    this.dispatch(pass, 'settle', cap / 256);
    this.dispatch(pass, 'breed', cap / 64);
    if (this.immigrating) {
      this.dispatch(pass, 'immigrate', (this.immigrants[0] + this.immigrants[1]) / 64);
      this.immigrating = false;
      this.immigrants = [0, 0];
    }
  }

  private ensureGroups() {
    if (this.boundPlants !== this.vegetation.state) {
      this.boundPlants = this.vegetation.state;
      this.makeGroups();
    }
  }

  private dispatch(pass: GPUComputePassEncoder, entry: Entry, groups: number) {
    pass.setPipeline(this.pipelines[entry]);
    pass.setBindGroup(0, this.groups[entry]);
    pass.dispatchWorkgroups(Math.max(1, Math.ceil(groups)));
  }

  dispose() {
    for (const b of this.owned) b.destroy();
  }
}
