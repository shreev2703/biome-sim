import { createUniform, type GpuContext } from '../core/gpu';
import { defineParams } from '../core/params';
import type { Climate } from '../sim/climate';
import { seasonBlend } from '../sim/season_math';

/**
 * Look: shading mode, debug views and the X-Toon tone textures
 * (Barla, Thollot & Markosian, "X-Toon: An Extended Toon Shader", NPAR 2006).
 * A 2D tone texture is indexed by a lighting term (x) and a detail term (y); detail falls
 * with distance, so far terrain flattens toward one hazy tone (levels of abstraction and
 * aerial perspective). One texture layer per season, blended like the climate.
 */
export const LookParams = defineParams('LookParams', {
  view: 'u32',
  stylized: 'u32',
  seasonA: 'u32',
  seasonB: 'u32',
  seasonMix: 'f32',
  zMin: 'f32',      // distance where detail starts to drop
  zRatio: 'f32',    // detail reaches 0 at zMin * zRatio
  gain: 'f32',      // tone texture is 8-bit, lit values above 1 come from here
  shadows: 'u32',
  tintFar: 'u32',   // color far flowers so the detail levels can be seen
  farPixels: 'f32', // flowers smaller than this on screen use the far mesh
  culling: 'u32',
  detailLevels: 'u32',
  showPlants: 'u32',
  showFauna: 'u32',
  _pad: 'u32',
});

export const VIEWS = [
  'shaded', 'height', 'moisture', 'slope', 'temperature', 'snow', 'water', 'rain map',
  'species', 'viability', 'root cover',
] as const;

const TONE_W = 128;
const TONE_ROWS = 16;

interface Tones { shadow: number[]; lit: number[]; haze: number[] }

const DEFAULT_TONES: Tones[] = [
  { shadow: [0.38, 0.42, 0.58], lit: [1.0, 0.99, 0.92], haze: [0.72, 0.78, 0.86] },
  { shadow: [0.36, 0.4, 0.56], lit: [1.0, 0.97, 0.86], haze: [0.66, 0.76, 0.9] },
  { shadow: [0.46, 0.38, 0.46], lit: [1.0, 0.9, 0.76], haze: [0.82, 0.76, 0.68] },
  { shadow: [0.5, 0.56, 0.7], lit: [0.9, 0.95, 1.0], haze: [0.8, 0.83, 0.88] },
];

export class Look {
  view: (typeof VIEWS)[number] = 'shaded';
  stylized = true;
  shadows = true;
  zMin = 20;
  zRatio = 8;
  gain = 1.3;
  bands = 3;
  tintFar = false;
  farPixels = 32;
  culling = true;
  freezeCulling = false;
  detailLevels = true;
  showPlants = true;
  showFauna = true;
  readonly tones: Tones[] = DEFAULT_TONES.map((t) => structuredClone(t));

  readonly uniform: GPUBuffer;
  readonly toneTexture: GPUTexture;
  readonly sampler: GPUSampler;

  constructor(private readonly gpu: GpuContext) {
    this.uniform = createUniform(gpu, LookParams.byteSize, 'look');
    this.toneTexture = gpu.device.createTexture({
      label: 'look.tones',
      size: [TONE_W, TONE_ROWS, 4],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.sampler = gpu.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    for (let i = 0; i < 4; i++) this.writeTones(i);
  }

  /** Regenerates one season's tone layer: banded at full detail, flat haze at none. */
  writeTones(layer: number) {
    const t = this.tones[layer];
    const data = new Uint8Array(TONE_W * TONE_ROWS * 4);
    for (let row = 0; row < TONE_ROWS; row++) {
      const detail = 1 - row / (TONE_ROWS - 1);
      for (let col = 0; col < TONE_W; col++) {
        const x = col / (TONE_W - 1);
        // Soft steps: a staircase with smoothed risers.
        const n = Math.max(1, this.bands);
        const s = x * n;
        const step = Math.floor(s);
        const f = s - step;
        const stair = (step + smooth(0.4, 0.6, f)) / n;
        const banded = detail * stair + (1 - detail) * (0.35 + 0.3 * x);
        const k = Math.min(1, Math.max(0, banded));
        const hazeMix = (1 - detail) * 0.6;
        for (let c = 0; c < 3; c++) {
          const tone = t.shadow[c] + (t.lit[c] - t.shadow[c]) * k;
          data[(row * TONE_W + col) * 4 + c] = Math.round(255 * Math.min(1, tone * (1 - hazeMix) + t.haze[c] * hazeMix));
        }
        data[(row * TONE_W + col) * 4 + 3] = 255;
      }
    }
    this.gpu.device.queue.writeTexture({ texture: this.toneTexture, origin: [0, 0, layer] }, data, { bytesPerRow: TONE_W * 4 }, [TONE_W, TONE_ROWS, 1]);
  }

  upload(climate: Climate) {
    const b = seasonBlend(climate.season);
    this.gpu.device.queue.writeBuffer(this.uniform, 0, LookParams.pack({
      view: Math.max(0, VIEWS.indexOf(this.view)),
      stylized: this.stylized ? 1 : 0,
      seasonA: b.i,
      seasonB: b.j,
      seasonMix: b.t,
      zMin: this.zMin,
      zRatio: Math.max(1.001, this.zRatio),
      gain: this.gain,
      shadows: this.shadows ? 1 : 0,
      tintFar: this.tintFar ? 1 : 0,
      farPixels: this.farPixels,
      culling: this.culling ? 1 : 0,
      detailLevels: this.detailLevels ? 1 : 0,
      showPlants: this.showPlants ? 1 : 0,
      showFauna: this.showFauna ? 1 : 0,
      _pad: 0,
    }));
  }
}

function smooth(a: number, b: number, x: number) {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** WGSL helpers for the tone lookup; needs `L: LookParams`, `tones`, `toneSampler`. */
export const LOOK_WGSL = /* wgsl */ `
fn detailDepth(z: f32) -> f32 {
  return clamp(1.0 - log(max(z, L.zMin) / L.zMin) / log(L.zRatio), 0.0, 1.0);
}
fn xtoon(x: f32, d: f32) -> vec3f {
  let uv = vec2f(clamp(x, 0.004, 0.996), clamp(1.0 - d, 0.03, 0.97));
  let a = textureSampleLevel(tones, toneSampler, uv, L.seasonA, 0.0).rgb;
  let b = textureSampleLevel(tones, toneSampler, uv, L.seasonB, 0.0).rgb;
  return mix(a, b, L.seasonMix) * L.gain;
}
`;
