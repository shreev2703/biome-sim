import { Readback, type GpuContext } from '../core/gpu';
import type { FaunaModule } from '../sim/fauna/fauna';
import { EVENT_KINDS, MAX_SPECIES, type VegetationModule } from '../sim/vegetation/vegetation';
import { FAUNA_COLORS, SPECIES_COLORS } from '../render/palette';

const VEG_BYTES = MAX_SPECIES * EVENT_KINDS * 4;
const STATS_U32 = 16;
const HISTORY = 240;

export interface FaunaStats {
  alive: [number, number];
  births: [number, number];
  starved: [number, number];
  old: [number, number];
  eaten: number;
  grazed: number;
  maxGeneration: number;
  meanGeneration: [number, number];
  meanEnergy: [number, number];
}

/** Decodes the fauna stats buffer (layout of Stats in fauna.wgsl). */
export function decodeFaunaStats(u: Uint32Array): FaunaStats {
  const mean = (sum: number, n: number) => (n > 0 ? sum / n : 0);
  return {
    alive: [u[0], u[1]],
    births: [u[2], u[3]],
    starved: [u[4], u[5]],
    old: [u[6], u[7]],
    eaten: u[8],
    grazed: u[9],
    maxGeneration: u[10],
    meanGeneration: [mean(u[12], u[0]), mean(u[13], u[1])],
    meanEnergy: [mean(u[14], u[0]) / 1000, mean(u[15], u[1]) / 1000],
  };
}

/**
 * Population census: reads plant and animal counts back a few times a second (never
 * stalling the GPU) and draws them as a strip chart.
 */
export class Census {
  plants: number[] = new Array(MAX_SPECIES).fill(0);
  fauna: FaunaStats | null = null;
  /** Samples received since construction. */
  samples = 0;
  readonly element: HTMLDivElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly text: HTMLDivElement;
  private readonly readback: Readback;
  private history: { plants: number[]; animals: [number, number] }[] = [];
  private lastSample = -1;

  constructor(gpu: GpuContext, private readonly vegetation: VegetationModule, private readonly faunaModule: FaunaModule, private readonly speciesNames: () => string[]) {
    this.readback = new Readback(gpu, VEG_BYTES + STATS_U32 * 4, 'census');
    this.element = document.createElement('div');
    this.element.className = 'panel census';
    this.canvas = document.createElement('canvas');
    this.canvas.width = 300;
    this.canvas.height = 110;
    this.text = document.createElement('div');
    this.text.className = 'census-text';
    this.element.append(this.title('Census'), this.canvas, this.text);
  }

  private title(t: string) {
    const h = document.createElement('div');
    h.className = 'panel-title';
    h.textContent = t;
    return h;
  }

  clear() {
    this.history = [];
    this.lastSample = -1;
  }

  /** Records the copy when a sample is due (every `every` real seconds). */
  request(encoder: GPUCommandEncoder, now: number, every = 0.25) {
    if (this.lastSample >= 0 && now - this.lastSample < every) return;
    if (this.readback.request(encoder, (enc, staging) => {
      enc.copyBufferToBuffer(this.vegetation.events, 0, staging, 0, VEG_BYTES);
      enc.copyBufferToBuffer(this.faunaModule.stats, 0, staging, VEG_BYTES, STATS_U32 * 4);
    })) this.lastSample = now;
  }

  resolve() {
    this.readback.resolve((data) => {
      const ev = new Uint32Array(data, 0, VEG_BYTES / 4);
      this.plants = Array.from({ length: MAX_SPECIES }, (_, s) => ev[s * EVENT_KINDS]);
      this.fauna = decodeFaunaStats(new Uint32Array(data, VEG_BYTES, STATS_U32));
      this.samples++;
      this.history.push({ plants: this.plants.slice(), animals: [...this.fauna.alive] });
      if (this.history.length > HISTORY) this.history.shift();
      this.draw();
    });
  }

  private draw() {
    const ctx = this.canvas.getContext('2d')!;
    const { width: w, height: h } = this.canvas;
    ctx.clearRect(0, 0, w, h);
    const n = this.vegetation.settings.speciesCount;
    const half = h / 2 - 4;
    const maxPlants = Math.max(1, ...this.history.flatMap((s) => s.plants.slice(0, n)));
    const maxAnimals = Math.max(1, ...this.history.flatMap((s) => s.animals));
    const x = (i: number) => (i / (HISTORY - 1)) * w;
    const line = (values: number[], max: number, top: number, color: number[]) => {
      ctx.strokeStyle = `rgb(${color.map((c) => Math.round(c * 255)).join(',')})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      values.forEach((v, i) => {
        const y = top + half - (v / max) * half;
        if (i === 0) ctx.moveTo(x(i), y);
        else ctx.lineTo(x(i), y);
      });
      ctx.stroke();
    };
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    ctx.fillRect(0, 0, w, half);
    ctx.fillRect(0, half + 8, w, half);
    for (let s = 0; s < n; s++) line(this.history.map((e) => e.plants[s]), maxPlants, 0, SPECIES_COLORS[s]);
    line(this.history.map((e) => e.animals[0]), maxAnimals, half + 8, [0.95, 0.85, 0.6]);
    line(this.history.map((e) => e.animals[1]), maxAnimals, half + 8, [0.95, 0.4, 0.35]);

    const names = this.speciesNames();
    const plantRows = this.plants.slice(0, n).map((c, s) => {
      const col = SPECIES_COLORS[s].map((v) => Math.round(v * 255)).join(',');
      return `<span style="color:rgb(${col})">■</span> ${names[s]} ${c.toLocaleString()}`;
    });
    const f = this.fauna;
    const fc = (k: number) => FAUNA_COLORS[k].map((v) => Math.round(Math.min(1, v * 1.6) * 255)).join(',');
    const faunaRows = f
      ? [
          `<span style="color:rgb(${fc(0)})">●</span> grazers ${f.alive[0].toLocaleString()} · gen ${f.meanGeneration[0].toFixed(1)} · energy ${(f.meanEnergy[0] * 100).toFixed(0)}%`,
          `<span style="color:rgb(240,100,90)">●</span> predators ${f.alive[1].toLocaleString()} · gen ${f.meanGeneration[1].toFixed(1)} · energy ${(f.meanEnergy[1] * 100).toFixed(0)}%`,
          `born ${(f.births[0] + f.births[1]).toLocaleString()} · starved ${(f.starved[0] + f.starved[1]).toLocaleString()} · old age ${(f.old[0] + f.old[1]).toLocaleString()}`,
          `caught ${f.eaten.toLocaleString()} · plants grazed ${f.grazed.toLocaleString()} · max generation ${f.maxGeneration}`,
        ]
      : [];
    this.text.innerHTML = [...plantRows, ...faunaRows].join('<br>');
  }
}
