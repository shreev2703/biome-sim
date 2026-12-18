// Vegetation step, a cellular automaton after Cordonnier et al. 2017, one plant per cell:
// empty cells are seeded from healthy neighbors upwind, plants age and die faster the
// less viable their cell is, dying plants wilt before the cell frees up. Seasons act
// through temperature (cold plants sleep, frost kills the less hardy), neighbors compete
// for room and moisture, and grazers remove the plants they eat.

@group(0) @binding(0) var<uniform> E: Env;
@group(0) @binding(1) var<storage, read> T: TickState;
@group(0) @binding(2) var<uniform> V: VegParams;
@group(0) @binding(3) var<storage, read> S: array<Species>;
@group(0) @binding(4) var height: texture_2d<f32>;
@group(0) @binding(5) var moisture: texture_2d<f32>;
@group(0) @binding(6) var snow: texture_2d<f32>;
@group(0) @binding(7) var stateIn: texture_2d<u32>;
@group(0) @binding(8) var stateOut: texture_storage_2d<rgba16uint, write>;
@group(0) @binding(9) var coverOut: texture_storage_2d<r32float, write>;
@group(0) @binding(10) var<storage, read_write> grazing: array<u32>;
@group(0) @binding(11) var<storage, read_write> events: array<atomic<u32>>;

const SNOW_COVER = 0.001; // enough snow to stop seeds sprouting

// Event kinds, in the order census.ts reads them.
const ALIVE = 0u;
const SEEDED = 1u;
const SPROUTED = 2u;
const STRESSED = 3u;
const CROWDED = 4u;
const AGED = 5u;
const EATEN = 6u;
const NO_DEATH = 99u;

fn record(id: u32, kind: u32) {
  atomicAdd(&events[id * EVENT_KINDS + kind], 1u);
}

fn plant(id: u32, age: u32, v: f32, a: u32) -> vec4u {
  return vec4u(id + 1u, min(age, 65535u), u32(clamp(v, 0.0, 1.0) * 65535.0), a);
}

/** Healthy species in the i-th cell of the (2r+1)^2 square around p, skipping p. */
fn neighborSpecies(p: vec2i, r: i32, i: u32, n: i32) -> u32 {
  let side = 2 * r + 1;
  let count = u32(side * side - 1);
  let k = i32(min(i, count - 1u));
  let kk = select(k, k + 1, k >= (side * side) / 2);
  let q = clamp(p + vec2i(kk % side, kk / side) - r, vec2i(0), vec2i(n - 1));
  let cell = textureLoad(stateIn, q, 0);
  return select(0u, cell.r, wiltLeft(cell.a) == 0u);
}

fn deathCause(aged: bool, v: f32, crowded: bool, roll: f32) -> u32 {
  let stress = V.mortality * (1.0 - v);
  if (aged) { return AGED; }
  if (roll < stress) { return STRESSED; }
  if (crowded && roll < stress + 0.25) { return CROWDED; }
  return NO_DEATH;
}

@compute @workgroup_size(64)
fn clearEvents(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < arrayLength(&events)) { atomicStore(&events[gid.x], 0u); }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = gridOf(height);
  let p = vec2i(gid.xy);
  if (any(p >= vec2i(n))) { return; }
  let idx = u32(p.y * n + p.x);

  let h = loadField(height, p);
  let m = textureLoad(moisture, p, 0).r;
  let g = heightGradient(height, p);
  let slope = gradientSlope(g);
  let season = seasonAt(T.tick);
  let t = temperature(airTempAt(season), h, gradientNormal(g), sunDirAt(season));
  let stepIndex = T.tick / V.interval;
  let r0 = rand01(V.seed, gid.xy, stepIndex, 1u);
  let r1 = rand01(V.seed, gid.xy, stepIndex, 2u);
  let r2 = rand01(V.seed, gid.xy, stepIndex, 3u);
  let r3 = rand01(V.seed, gid.xy, stepIndex, 4u);
  let newSeed = u32(r3 * 256.0) & 255u;

  var cell = vec4u(0u);

  if (V.mode == 0u) {
    // Initial planting, as if warm everywhere.
    let best = bestSpecies(h, slope, m, 100.0);
    if (r0 < best.viability * best.viability * V.spawnRate * 0.3) {
      cell = plant(best.id, u32(mix(0.3, 0.7, r1) * f32(V.lifespan)), best.viability, packPlantA(newSeed, 0u));
    }
    grazing[idx] = 0u;
  } else {
    cell = textureLoad(stateIn, p, 0);
    let grazed = grazing[idx] != 0u;
    grazing[idx] = 0u;

    // Awake neighbors take room and water.
    var occupied = 0.0;
    var water = m;
    for (var i = 0u; i < 8u; i++) {
      let nb = neighborSpecies(p, 1, i, n);
      if (nb != 0u && !asleep(nb - 1u, t)) {
        occupied += 1.0;
        water -= S[nb - 1u].thirst;
      }
    }
    water = max(water, 0.0);

    if (cell.r != 0u && grazed) {
      record(cell.r - 1u, EATEN);
      cell = vec4u(0u);
    } else if (cell.r != 0u) {
      let id = cell.r - 1u;
      let v = viability(id, h, slope, water);
      let seed = plantSeed(cell.a);
      let lc = lifecycle(gid.xy, seed);
      var age = cell.g + 1u;
      var left = wiltLeft(cell.a);

      if (left > 0u) {
        left -= 1u; // wilting: count down, free the cell when it runs out
      } else if (asleep(id, t)) {
        age = 0u; // dormant: only frost kills it, it regrows from a bud
        if (r0 < V.mortality * (1.0 - S[id].hardy)) {
          left = lc.wiltSteps;
          record(id, STRESSED);
        }
      } else {
        let aged = f32(age) >= lc.life - f32(lc.wiltSteps);
        let cause = deathCause(aged, v, occupied >= S[id].crowd, r0);
        if (cause != NO_DEATH) {
          left = lc.wiltSteps;
          record(id, cause);
        }
      }

      if (wiltLeft(cell.a) > 0u && left == 0u) {
        cell = vec4u(0u);
      } else {
        cell = plant(id, age, v, packPlantA(seed, left));
      }
    } else if (textureLoad(snow, p, 0).r < SNOW_COVER) {
      // The parent is looked for upwind, so its seed has landed downwind of it.
      let drift = vec2i(round(E.windDir * E.windStrength * V.seedDrift * r2));
      let parent = neighborSpecies(p - drift, 2, u32(r1 * 24.0), n);
      if (parent != 0u && !asleep(parent - 1u, t) && occupied + 1.0 < S[parent - 1u].crowd) {
        let v = min(viability(parent - 1u, h, slope, water), warmth(parent - 1u, t));
        if (r0 < V.spawnRate * v * v) {
          cell = plant(parent - 1u, 0u, v, packPlantA(newSeed, 0u));
          record(parent - 1u, SEEDED);
        }
      } else if (r0 < 0.0005) {
        let best = bestSpecies(h, slope, water, t);
        if (best.viability > 0.5) {
          cell = plant(best.id, 0u, best.viability, packPlantA(newSeed, 0u));
          record(best.id, SPROUTED);
        }
      }
    }
  }

  if (cell.r != 0u) { record(cell.r - 1u, ALIVE); }
  textureStore(stateOut, p, cell);
  textureStore(coverOut, p, vec4f(rootHold(cell), 0.0, 0.0, 0.0));
}
