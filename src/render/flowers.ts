import { bindGroup, createStorage, shaderModule, type GpuContext } from '../core/gpu';
import noiseWgsl from '../shaders/noise.wgsl?raw';
import envWgsl from '../shaders/env.wgsl?raw';
import { Env } from '../sim/climate';
import type { Fields } from '../sim/fields';
import plantsLibWgsl from '../sim/vegetation/plants_lib.wgsl?raw';
import { MAX_SPECIES, VegParams, type VegetationModule } from '../sim/vegetation/vegetation';
import { CAMERA_WGSL } from './camera';
import type { Drawable, RenderContext } from './frame';
import { LOOK_WGSL, LookParams, type Look } from './look';
import { SPECIES_COLORS } from './palette';
import flowersWgsl from './flowers.wgsl?raw';

export interface FlowerShape {
  scale: number;
  stemHeight: number;
  stemRadius: number;
  stemBend: number;
  leafLength: number;
  leafWidth: number;
  leafDroop: number;
  leafCount: number;
  petalLength: number;
  petalWidth: number;
  petalCup: number;
  petalCount: number;
  centerRadius: number;
  petalColor: number[];
  centerColor: number[];
  stemColor: number[];
}

const BASE: Omit<FlowerShape, 'petalColor'> = {
  scale: 0.55,
  stemHeight: 1,
  stemRadius: 0.02,
  stemBend: 0.1,
  leafLength: 0.3,
  leafWidth: 0.12,
  leafDroop: 0.1,
  leafCount: 2,
  petalLength: 0.25,
  petalWidth: 0.15,
  petalCup: 0.4,
  petalCount: 6,
  centerRadius: 0.06,
  centerColor: [0.9, 0.75, 0.2],
  stemColor: [0.25, 0.45, 0.18],
};

// Per-species variations on the base flower.
const VARIANTS: Partial<FlowerShape>[] = [
  { petalCount: 8, petalCup: 0.6, petalWidth: 0.17 },                         // meadow rose
  { petalCount: 4, petalLength: 0.3, petalWidth: 0.22, petalCup: 0.5, centerColor: [0.15, 0.12, 0.1] }, // dune poppy
  { petalCount: 10, petalLength: 0.2, petalWidth: 0.06, petalCup: 0.1 },      // hill aster
  { petalCount: 10, petalLength: 0.18, petalWidth: 0.07, petalCup: 0.05, stemHeight: 0.6 }, // alpine daisy
  { petalCount: 5, petalLength: 0.2, petalWidth: 0.16, petalCup: 0.7, stemHeight: 0.7 },  // marsh marigold
  { petalCount: 6, petalLength: 0.16, petalWidth: 0.1, petalCup: 0.9, stemBend: 0.35 },   // bluebell
  { petalCount: 4, petalLength: 0.1, petalWidth: 0.08, petalCup: 0.8, stemHeight: 0.5, leafCount: 2 }, // heather
  { petalCount: 9, petalLength: 0.12, petalWidth: 0.05, petalCup: 0.6, stemHeight: 0.45, centerColor: [0.95, 0.85, 0.9] }, // clover
];

const SHAPE_BYTES = 112;
const INSTANCE_BYTES = 32;

/** Budgets per level: segments around and along each part. */
const NEAR = { STEM_U: 6, STEM_V: 5, LEAF_U: 4, PETAL_U: 4, CENTER_SEG: 8 };
const FAR = { STEM_U: 2, STEM_V: 3, LEAF_U: 2, PETAL_U: 2, CENTER_SEG: 4 };
const MAX_LEAVES = 2;
const MAX_PETALS = 10;

function vertexCount(l: typeof NEAR) {
  return 6 * (l.STEM_U * l.STEM_V + MAX_LEAVES * l.LEAF_U * 2 + MAX_PETALS * l.PETAL_U * 2 + l.CENTER_SEG);
}

/** Flowers from the plant grid: GPU culling and two detail levels, drawn indirectly. */
export class FlowerRenderer implements Drawable {
  readonly shapes: FlowerShape[] = VARIANTS.map((v, i) => ({ ...BASE, petalColor: [...SPECIES_COLORS[i]], ...v }));
  /** Last counts read back: [near, far]. */
  counts: [number, number] = [0, 0];

  private readonly shapeBuffer: GPUBuffer;
  private readonly args: GPUBuffer;
  private readonly lists: GPUBuffer[];
  private readonly cullPipeline: GPUComputePipeline;
  private readonly drawPipelines: GPURenderPipeline[];
  private readonly cullGroups = new Map<GPUTexture, GPUBindGroup>();
  private readonly drawGroups: GPUBindGroup[][];
  private readonly zeroArgs: Uint32Array<ArrayBuffer>;
  private readonly readArgs: GPUBuffer;
  private reading = false;

  constructor(
    private readonly gpu: GpuContext,
    private readonly ctx: RenderContext,
    private readonly fields: Fields,
    private readonly vegetation: VegetationModule,
    private readonly look: Look,
  ) {
    const cells = fields.config.grid * fields.config.grid;
    this.shapeBuffer = createStorage(gpu, SHAPE_BYTES * MAX_SPECIES, 'flowers.shapes');
    this.args = createStorage(gpu, 32, 'flowers.args', GPUBufferUsage.INDIRECT);
    this.readArgs = gpu.device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.lists = [0, 1].map((i) => createStorage(gpu, INSTANCE_BYTES * cells, `flowers.list${i}`));
    this.zeroArgs = new Uint32Array([vertexCount(NEAR), 0, 0, 0, vertexCount(FAR), 0, 0, 0]);

    const sources = [CAMERA_WGSL, Env.wgsl, LookParams.wgsl, VegParams.wgsl, noiseWgsl, envWgsl, LOOK_WGSL, plantsLibWgsl, flowersWgsl];
    const module = shaderModule(gpu, 'flowers', ...sources);
    this.cullPipeline = gpu.device.createComputePipeline({ label: 'flowers.cull', layout: 'auto', compute: { module, entryPoint: 'cull' } });

    // The draw pipelines share one explicit layout so the camera group fits both levels.
    const vf = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const g0 = gpu.device.createBindGroupLayout({
      label: 'flowers.draw0',
      entries: [
        { binding: 0, visibility: vf, buffer: { type: 'uniform' } },
        { binding: 1, visibility: vf, buffer: { type: 'uniform' } },
        { binding: 2, visibility: vf, buffer: { type: 'uniform' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 11, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: '2d-array' } },
        { binding: 12, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    const g1 = gpu.device.createBindGroupLayout({
      label: 'flowers.draw1',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }],
    });
    const layout = gpu.device.createPipelineLayout({ bindGroupLayouts: [g0, g1] });
    // The draw module leaves out the cull section and the plant library it needs.
    const drawModule = shaderModule(gpu, 'flowers.draw', CAMERA_WGSL, Env.wgsl, LookParams.wgsl, noiseWgsl, envWgsl, LOOK_WGSL,
      flowersWgsl.replace(/\/\/ ---- Cull[\s\S]*?\/\/ ---- Draw -+/, '// ---- Draw'));
    this.drawPipelines = [NEAR, FAR].map((budget, level) =>
      gpu.device.createRenderPipeline({
        label: `flowers.draw${level}`,
        layout,
        vertex: { module: drawModule, entryPoint: 'vs', constants: { ...budget, FAR: level === 1 ? 1 : 0 } },
        fragment: { module: drawModule, entryPoint: 'fs', targets: [{ format: ctx.format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
        multisample: { count: ctx.samples },
      }),
    );
    const shared = gpu.device.createBindGroup({
      layout: g0,
      entries: [
        { binding: 0, resource: { buffer: ctx.camera } },
        { binding: 1, resource: { buffer: ctx.env } },
        { binding: 2, resource: { buffer: look.uniform } },
        { binding: 3, resource: { buffer: this.shapeBuffer } },
        { binding: 11, resource: look.toneTexture.createView({ dimension: '2d-array' }) },
        { binding: 12, resource: look.sampler },
      ],
    });
    this.drawGroups = this.lists.map((list) => [shared, gpu.device.createBindGroup({ layout: g1, entries: [{ binding: 0, resource: { buffer: list } }] })]);
    this.uploadShapes();
  }

  uploadShapes() {
    const data = new Float32Array((SHAPE_BYTES / 4) * MAX_SPECIES);
    this.shapes.forEach((s, i) => {
      const o = i * (SHAPE_BYTES / 4);
      data.set([s.scale, s.stemHeight, s.stemRadius, s.stemBend], o);
      data.set([s.leafLength, s.leafWidth, s.leafDroop, Math.min(MAX_LEAVES, s.leafCount)], o + 4);
      data.set([s.petalLength, s.petalWidth, s.petalCup, Math.min(MAX_PETALS, Math.round(s.petalCount))], o + 8);
      data.set([s.centerRadius, 0, 0, 0], o + 12);
      data.set([...s.petalColor, 1], o + 16);
      data.set([...s.centerColor, 1], o + 20);
      data.set([...s.stemColor, 1], o + 24);
    });
    this.gpu.device.queue.writeBuffer(this.shapeBuffer, 0, data);
  }

  private cullGroup() {
    const plants = this.vegetation.state;
    let g = this.cullGroups.get(plants);
    if (!g) {
      g = bindGroup(this.gpu, this.cullPipeline, {
        0: { buffer: this.ctx.camera },
        1: { buffer: this.ctx.env },
        2: { buffer: this.look.uniform },
        3: { buffer: this.shapeBuffer },
        4: { buffer: this.vegetation.paramsBuffer },
        5: { buffer: this.vegetation.speciesBuffer },
        6: plants.createView(),
        7: this.fields.height.createView(),
        8: { buffer: this.args },
        9: { buffer: this.lists[0] },
        10: { buffer: this.lists[1] },
      }, 'flowers.cull');
      this.cullGroups.set(plants, g);
    }
    return g;
  }

  prepare(encoder: GPUCommandEncoder) {
    this.gpu.device.queue.writeBuffer(this.args, 0, this.zeroArgs);
    const pass = encoder.beginComputePass({ label: 'flowers.cull' });
    pass.setPipeline(this.cullPipeline);
    pass.setBindGroup(0, this.cullGroup());
    const n = Math.ceil(this.fields.config.grid / 8);
    pass.dispatchWorkgroups(n, n);
    pass.end();
    if (!this.reading) {
      this.reading = true;
      encoder.copyBufferToBuffer(this.args, 0, this.readArgs, 0, 32);
      this.pendingRead = true;
    }
  }

  private pendingRead = false;

  /** Call after submit: reads back how many flowers each level drew. */
  afterSubmit() {
    if (!this.pendingRead) return;
    this.pendingRead = false;
    this.readArgs.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Uint32Array(this.readArgs.getMappedRange());
      this.counts = [a[1], a[5]];
      this.readArgs.unmap();
      this.reading = false;
    }, () => (this.reading = false));
  }

  draw(pass: GPURenderPassEncoder) {
    if (!this.look.showPlants) return;
    for (let level = 0; level < 2; level++) {
      pass.setPipeline(this.drawPipelines[level]);
      pass.setBindGroup(0, this.drawGroups[level][0]);
      pass.setBindGroup(1, this.drawGroups[level][1]);
      pass.drawIndirect(this.args, level * 16);
    }
  }
}
