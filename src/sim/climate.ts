import type { WorldConfig } from '../core/config';
import { createUniform, type GpuContext } from '../core/gpu';
import { defineParams, type Values } from '../core/params';
import { SKY_COLOR } from '../render/palette';
import { advanceSeason, lerp, lerp3, nearestSeason, seasonBlend, SEASON_NAMES } from './season_math';

/**
 * Env: one uniform shared by every simulation and render shader.
 * Sim-side values are functions of the GPU tick (see env.wgsl), so they agree for any
 * batching of ticks; the "now" values are for drawing the current frame.
 */
export const Env = defineParams('Env', {
  // world
  worldSize: 'f32',
  heightScale: 'f32',
  seaLevel: 'f32',
  tickSeconds: 'f32',
  seed: 'u32',
  baseTick: 'u32',  // tick at which seasonBase and windOffsetBase hold
  cycling: 'u32',   // 1 = seasons advance with ticks
  _pad0: 'u32',
  // seasons
  seasonBase: 'f32',
  sunAzimuth: 'f32',
  seasonNow: 'f32',
  airTempNow: 'f32',
  seasonTicks: 'vec4f',   // ticks per season
  seasonTemp: 'vec4f',    // air temperature at sea level, deg C
  seasonSunElev: 'vec4f', // radians
  sunDirNow: 'vec4f',     // xyz, w = shadow softness
  // wind and clouds
  windDir: 'vec2f',
  windOffsetBase: 'vec2f',
  windStrength: 'f32',
  cloudDrift: 'f32', // world units per sim second
  realTime: 'f32',   // seconds, for purely visual motion (sway)
  cloudCover: 'f32',
  cloudAlpha: 'f32',
  cloudScale: 'f32',
  cloudLayers: 'f32',
  cloudHeight: 'f32',
  cloudSize: 'f32',
  cloudSpacing: 'f32',
  cloudRain: 'f32', // 1 = rain only under clouds
  rainGain: 'f32',  // keeps the map-average rain at the rain rate
  windOffsetNow: 'vec2f',
  // render colors for this frame
  grass: 'vec4f',
  dryGrass: 'vec4f',
  light: 'vec4f',   // sun tint
  sky: 'vec4f',     // rgb, w = fog density
  fogStart: 'f32',
  precipitation: 'f32', // 0 rain, 1 snow, for drawing
  rainRate: 'f32',
  _pad1: 'f32',
});
export type EnvValues = Values<typeof Env.fields>;

export interface SeasonLook {
  seconds: number; // real seconds at speed 1
  airTemp: number;
  sunElevation: number; // degrees
  grass: number[];
  dryGrass: number[];
  light: number[];
  sky: number[];
  fogDensity: number;
  fogStart: number;
}

export const DEFAULT_LOOKS: SeasonLook[] = [
  { seconds: 10, airTemp: 14, sunElevation: 36, grass: [0.36, 0.66, 0.22], dryGrass: [0.68, 0.72, 0.36], light: [1, 1, 0.95], sky: [...SKY_COLOR], fogDensity: 0.002, fogStart: 60 },
  { seconds: 10, airTemp: 20, sunElevation: 55, grass: [0.12, 0.42, 0.12], dryGrass: [0.46, 0.55, 0.22], light: [1, 0.97, 0.88], sky: [0.5, 0.69, 0.95], fogDensity: 0.001, fogStart: 80 },
  { seconds: 10, airTemp: 10, sunElevation: 30, grass: [0.64, 0.33, 0.11], dryGrass: [0.78, 0.56, 0.22], light: [1, 0.9, 0.76], sky: [0.8, 0.75, 0.66], fogDensity: 0.003, fogStart: 50 },
  { seconds: 10, airTemp: -6, sunElevation: 18, grass: [0.34, 0.36, 0.34], dryGrass: [0.5, 0.49, 0.46], light: [0.84, 0.91, 1], sky: [0.8, 0.83, 0.87], fogDensity: 0.004, fogStart: 40 },
];

// Share of the map under rain at cloud cover 0, 0.1, ... 1 (measured over many cloud
// positions); its inverse keeps the map-average rain at the rain rate.
const RAIN_SHARE = [0.001, 0.011, 0.045, 0.127, 0.256, 0.418, 0.59, 0.747, 0.874, 0.951, 0.988];
const MAX_RAIN_GAIN = 8;
export const WIND_SPEED = 6; // world units per real second at strength 1, for drawing
const SUN_AZIMUTH = Math.atan2(0.484, 0.645);

export class Climate {
  readonly looks: SeasonLook[] = DEFAULT_LOOKS.map((l) => structuredClone(l));
  readonly wind = { direction: 20, strength: 1 };
  readonly clouds = { show: true, cover: 0.4, alpha: 0.85, scale: 0.045, layers: 3, rainUnderClouds: true };
  shadowSoftness = 0.15;
  /** Current season value, 0 spring .. 1. */
  season = 0.125;
  cycling = true;
  airTemp = DEFAULT_LOOKS[0].airTemp;
  sunDir: [number, number, number] = [0, 1, 0];
  sky: number[] = [...SKY_COLOR];
  realTime = 0;

  readonly uniform: GPUBuffer;
  private readonly data = new ArrayBuffer(Env.byteSize);
  private baseTick = 0;
  private seasonBase = 0;
  private windOffsetBase: [number, number] = [0, 0];
  private windKey = '';

  constructor(gpu: GpuContext, private readonly config: WorldConfig, private readonly device = gpu.device) {
    this.uniform = createUniform(gpu, Env.byteSize, 'env');
  }

  get now(): string {
    return SEASON_NAMES[nearestSeason(this.season)];
  }

  /** Jump to a season (the stages panel); the clock continues from there. */
  setSeason(value: number, tick: number) {
    this.season = ((value % 1) + 1) % 1;
    this.seasonBase = this.season;
    this.baseTick = tick;
  }

  setCycling(on: boolean, tick: number) {
    this.setSeason(this.season, tick);
    this.cycling = on;
  }

  reset() {
    this.baseTick = 0;
    this.seasonBase = this.season;
    this.windOffsetBase = [0, 0];
  }

  ticksPerSeason(): number[] {
    return this.looks.map((l) => Math.max(1, l.seconds * this.config.ticksPerSecond));
  }

  windDir(): [number, number] {
    const a = (this.wind.direction * Math.PI) / 180;
    return [Math.cos(a), Math.sin(a)];
  }

  /** Cloud drift in world units per sim second. */
  cloudDrift(tickSeconds: number): number {
    // Drawn clouds move at half the wind speed in real time; convert to sim time.
    return ((WIND_SPEED / 2) * this.wind.strength) / (this.config.ticksPerSecond * tickSeconds);
  }

  windOffsetAt(tick: number, tickSeconds: number): [number, number] {
    const d = this.windDir();
    const s = this.cloudDrift(tickSeconds) * (tick - this.baseTick) * tickSeconds;
    return [this.windOffsetBase[0] + d[0] * s, this.windOffsetBase[1] + d[1] * s];
  }

  rainGain(): number {
    const x = Math.min(Math.max(this.clouds.cover, 0), 1) * (RAIN_SHARE.length - 1);
    const i = Math.min(Math.floor(x), RAIN_SHARE.length - 2);
    const share = RAIN_SHARE[i] + (RAIN_SHARE[i + 1] - RAIN_SHARE[i]) * (x - i);
    return Math.min(1 / share, MAX_RAIN_GAIN);
  }

  /**
   * Uploads Env for a batch that starts at `tick` and draws the frame at `drawTick`.
   * Changing the wind re-bases the offset so clouds do not jump.
   */
  upload(tick: number, drawTick: number, tickSeconds: number, rainRate: number, realDt: number) {
    this.realTime += realDt;
    const key = `${this.wind.direction},${this.wind.strength},${tickSeconds}`;
    if (key !== this.windKey) {
      this.windOffsetBase = this.windOffsetAt(tick, tickSeconds);
      this.seasonBase = this.seasonAt(tick);
      this.baseTick = tick;
      this.windKey = key;
    }

    this.season = this.seasonAt(drawTick);
    const { i, j, t } = seasonBlend(this.season);
    const a = this.looks[i];
    const b = this.looks[j];
    this.airTemp = lerp(a.airTemp, b.airTemp, t);
    const elev = (lerp(a.sunElevation, b.sunElevation, t) * Math.PI) / 180;
    this.sunDir = [Math.cos(elev) * Math.cos(SUN_AZIMUTH), Math.sin(elev), Math.cos(elev) * Math.sin(SUN_AZIMUTH)];
    this.sky = lerp3(a.sky, b.sky, t);
    const winter = seasonBlend(this.season);
    const snowiness = (winter.i === 3 ? 1 - winter.t : 0) + (winter.j === 3 ? winter.t : 0);

    const ticks = this.ticksPerSeason();
    const cloudHeight = this.config.heightScale * 1.5;
    const values: EnvValues = {
      worldSize: this.config.worldSize,
      heightScale: this.config.heightScale,
      seaLevel: this.config.seaLevel,
      tickSeconds,
      seed: this.config.seed,
      baseTick: this.baseTick,
      cycling: this.cycling ? 1 : 0,
      _pad0: 0,
      seasonBase: this.seasonBase,
      sunAzimuth: SUN_AZIMUTH,
      seasonNow: this.season,
      airTempNow: this.airTemp,
      seasonTicks: ticks,
      seasonTemp: this.looks.map((l) => l.airTemp),
      seasonSunElev: this.looks.map((l) => (l.sunElevation * Math.PI) / 180),
      sunDirNow: [...this.sunDir, this.shadowSoftness],
      windDir: this.windDir(),
      windOffsetBase: this.windOffsetBase,
      windStrength: this.wind.strength,
      cloudDrift: this.cloudDrift(tickSeconds),
      realTime: this.realTime,
      cloudCover: this.clouds.cover,
      cloudAlpha: this.clouds.show ? this.clouds.alpha : 0,
      cloudScale: this.clouds.scale,
      cloudLayers: this.clouds.layers,
      cloudHeight,
      cloudSize: this.config.worldSize * 2.2,
      cloudSpacing: 1.5,
      cloudRain: this.clouds.rainUnderClouds ? 1 : 0,
      rainGain: this.rainGain(),
      windOffsetNow: this.windOffsetAt(drawTick, tickSeconds),
      grass: [...lerp3(a.grass, b.grass, t), 0],
      dryGrass: [...lerp3(a.dryGrass, b.dryGrass, t), 0],
      light: [...lerp3(a.light, b.light, t), 0],
      sky: [...this.sky, lerp(a.fogDensity, b.fogDensity, t)],
      fogStart: lerp(a.fogStart, b.fogStart, t),
      precipitation: snowiness > 0.5 || this.airTemp < 1 ? 1 : 0,
      rainRate,
      _pad1: 0,
    };
    this.device.queue.writeBuffer(this.uniform, 0, Env.pack(values, this.data));
  }

  private seasonAt(tick: number): number {
    if (!this.cycling) return this.seasonBase;
    return advanceSeason(this.seasonBase, tick - this.baseTick, this.ticksPerSeason());
  }

  dispose() {
    this.uniform.destroy();
  }
}
