import type { WorldConfig } from '../core/config';
import { createStorage, type GpuContext } from '../core/gpu';

/**
 * One simulation process (erosion, vegetation, animals, ...).
 *
 * Modules own their GPU state and expose shared fields (height, moisture, ...) as
 * readonly textures or buffers for other modules and the renderer. They never touch
 * the DOM, the canvas, or the URL, so the same module runs in a browser or headless.
 */
export interface SimModule {
  readonly name: string;
  /** When false the module's step is skipped (the stages panel toggles this). */
  enabled?: boolean;
  /** Rebuilds the initial state from config.seed. */
  reset(encoder: GPUCommandEncoder): void;
  /**
   * Uploads settings before a batch of ticks. Uniform writes land before the batch's
   * command buffer runs, so every tick in a batch sees the same settings.
   */
  beginBatch?(firstTick: number, count: number): void;
  /**
   * Encodes exactly one tick. Shaders read the current tick from the world's tick
   * buffer (TickState), so randomness is a function of (seed, cell, tick) and results do
   * not depend on how ticks are batched into frames.
   */
  step(pass: GPUComputePassEncoder, tick: number): void;
  dispose(): void;
}

/** WGSL for the tick buffer every sim shader can bind. */
export const TICK_WGSL = /* wgsl */ `
struct TickState { tick: u32, _a: u32, _b: u32, _c: u32 }
`;

const ADVANCE_WGSL = TICK_WGSL + /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> T: TickState;
@compute @workgroup_size(1) fn advance() { T.tick += 1u; }
`;

/** Runs modules in a fixed order inside one compute pass per batch of ticks. */
export class World {
  readonly modules: SimModule[] = [];
  /** TickState on the GPU, advanced after every tick. */
  readonly tickBuffer: GPUBuffer;
  private readonly advance: GPUComputePipeline;
  private readonly advanceGroup: GPUBindGroup;

  constructor(readonly gpu: GpuContext, readonly config: WorldConfig) {
    this.tickBuffer = createStorage(gpu, 16, 'world.tick');
    const module = gpu.device.createShaderModule({ label: 'world.advance', code: ADVANCE_WGSL });
    this.advance = gpu.device.createComputePipeline({ label: 'world.advance', layout: 'auto', compute: { module, entryPoint: 'advance' } });
    this.advanceGroup = gpu.device.createBindGroup({
      layout: this.advance.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.tickBuffer } }],
    });
  }

  add<M extends SimModule>(module: M): M {
    this.modules.push(module);
    return module;
  }

  reset(encoder: GPUCommandEncoder) {
    this.gpu.device.queue.writeBuffer(this.tickBuffer, 0, new Uint32Array(4));
    for (const m of this.modules) m.reset(encoder);
  }

  /** Encodes ticks [firstTick, firstTick + count). */
  run(encoder: GPUCommandEncoder, firstTick: number, count: number) {
    if (count <= 0) return;
    for (const m of this.modules) m.beginBatch?.(firstTick, count);
    const pass = encoder.beginComputePass({ label: 'sim' });
    for (let t = firstTick; t < firstTick + count; t++) {
      for (const m of this.modules) if (m.enabled !== false) m.step(pass, t);
      pass.setPipeline(this.advance);
      pass.setBindGroup(0, this.advanceGroup);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
  }

  dispose() {
    for (const m of this.modules) m.dispose();
    this.tickBuffer.destroy();
  }
}
