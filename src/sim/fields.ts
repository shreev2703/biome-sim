import type { WorldConfig } from '../core/config';
import { createGridTexture, type GpuContext } from '../core/gpu';

/**
 * The grids modules share, one texel per cell, r32float. Each field has exactly one
 * writer; everything else only reads it. Writers:
 *   height, moisture, water  <- erosion
 *   rainMul, meltWater, snow <- weather
 *   cover                    <- vegetation (roots holding soil, 0..1)
 *   grazing                  <- fauna (u32 buffer, cleared by each vegetation step)
 */
export class Fields {
  readonly height: GPUTexture;
  readonly moisture: GPUTexture;
  /** Water depth smoothed for drawing. */
  readonly water: GPUTexture;
  /** Rain multiplier from clouds (1 = mean rate). */
  readonly rainMul: GPUTexture;
  /** Water added (melt) or held back (snowfall) per sim second; may be negative. */
  readonly meltWater: GPUTexture;
  /** Snow pack, as the water it holds. */
  readonly snow: GPUTexture;
  /** Vegetation cover holding soil, 0..1. */
  readonly cover: GPUTexture;
  /** Grazing marks per cell (u32): nonzero where an animal ate the plant since the last vegetation step. */
  readonly grazing: GPUBuffer;

  constructor(private readonly gpu: GpuContext, readonly config: WorldConfig) {
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const make = (label: string) => createGridTexture(gpu, config.grid, 'r32float', usage, `field.${label}`);
    this.height = make('height');
    this.moisture = make('moisture');
    this.water = make('water');
    this.rainMul = make('rainMul');
    this.meltWater = make('meltWater');
    this.snow = make('snow');
    this.cover = make('cover');
    this.grazing = gpu.device.createBuffer({
      label: 'field.grazing',
      size: config.grid * config.grid * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.clear();
  }

  /** Neutral values: rain at the mean rate, no snow, bare ground, nothing grazed. */
  clear() {
    const n = this.config.grid;
    const fill = (t: GPUTexture, v: number) =>
      this.gpu.device.queue.writeTexture({ texture: t }, new Float32Array(n * n).fill(v), { bytesPerRow: n * 4 }, [n, n]);
    fill(this.rainMul, 1);
    fill(this.meltWater, 0);
    fill(this.snow, 0);
    fill(this.cover, 0);
    this.gpu.device.queue.writeBuffer(this.grazing, 0, new Uint32Array(n * n));
  }

  dispose() {
    for (const t of [this.height, this.moisture, this.water, this.rainMul, this.meltWater, this.snow, this.cover]) t.destroy();
    this.grazing.destroy();
  }
}
