// World configuration. Parsed once at startup; nothing else reads the URL.
// Everything a run depends on lives here so a run can be reproduced from its config.

export interface WorldConfig {
  /** Cells per side of the simulation grid. Multiple of 8, 64..4096. */
  grid: number;
  /** Width of the world in world units. Cell size is worldSize / grid. */
  worldSize: number;
  /** World-space height of a normalized height of 1. */
  heightScale: number;
  /** Normalized height of the sea surface at the map edge. */
  seaLevel: number;
  /** Seed for terrain and every stochastic process. */
  seed: number;
  /** Simulation ticks per real second at speed 1. */
  ticksPerSecond: number;
  /** Cap on ticks run in one frame, so a slow frame cannot spiral. */
  maxTicksPerFrame: number;
}

export const DEFAULT_CONFIG: Readonly<WorldConfig> = {
  grid: 512,
  worldSize: 100,
  heightScale: 18,
  seaLevel: 0.05,
  seed: 1,
  ticksPerSecond: 120,
  maxTicksPerFrame: 16,
};

const MIN_GRID = 64;
const MAX_GRID = 4096;

export function validateConfig(c: WorldConfig): string[] {
  const errors: string[] = [];
  if (!Number.isInteger(c.grid) || c.grid % 8 !== 0 || c.grid < MIN_GRID || c.grid > MAX_GRID) {
    errors.push(`grid must be a multiple of 8 in [${MIN_GRID}, ${MAX_GRID}], got ${c.grid}`);
  }
  if (!(c.worldSize > 0)) errors.push(`worldSize must be > 0, got ${c.worldSize}`);
  if (!(c.heightScale > 0)) errors.push(`heightScale must be > 0, got ${c.heightScale}`);
  if (!(c.seaLevel >= 0 && c.seaLevel < 1)) errors.push(`seaLevel must be in [0, 1), got ${c.seaLevel}`);
  if (!Number.isInteger(c.seed) || c.seed < 0) errors.push(`seed must be a non-negative integer, got ${c.seed}`);
  if (!(c.ticksPerSecond > 0)) errors.push(`ticksPerSecond must be > 0, got ${c.ticksPerSecond}`);
  if (!Number.isInteger(c.maxTicksPerFrame) || c.maxTicksPerFrame < 1) {
    errors.push(`maxTicksPerFrame must be an integer >= 1, got ${c.maxTicksPerFrame}`);
  }
  return errors;
}

/**
 * Builds a config from defaults plus URL query overrides (?grid=1024&seed=7).
 * Unknown keys are ignored; malformed or out-of-range values throw so a run
 * never silently uses a config other than the one asked for.
 */
export function parseConfig(query: string | URLSearchParams, base: WorldConfig = DEFAULT_CONFIG): WorldConfig {
  const params = typeof query === 'string' ? new URLSearchParams(query) : query;
  const config: WorldConfig = { ...base };
  for (const key of Object.keys(base) as (keyof WorldConfig)[]) {
    const raw = params.get(key);
    if (raw === null) continue;
    const value = Number(raw);
    if (raw.trim() === '' || !Number.isFinite(value)) throw new Error(`config: ${key}=${raw} is not a number`);
    config[key] = value;
  }
  const errors = validateConfig(config);
  if (errors.length) throw new Error(`config: ${errors.join('; ')}`);
  return config;
}

export const cellSize = (c: WorldConfig) => c.worldSize / c.grid;
