// Plant species, niches and lifecycle. Shared by the vegetation step and the flower
// renderer. Needs `S: array<Species>` and `V: VegParams` declared by the includer, plus
// noise.wgsl and env.wgsl.
//
// Plant cell (rgba16uint): r = species + 1 (0 = empty), g = age in steps,
// b = viability * 65535, a = plant seed (low 8 bits) | wilt steps left (high 8 bits).

struct Species {
  height: vec2f,   // normalized height range it thrives in
  moisture: vec2f, // moisture range
  slopeMax: f32,
  softness: f32,   // width of the ramps at the range ends
  cold: f32,       // deg C, coldest it grows at
  hardy: f32,      // 0..1 frost survival while dormant
  thirst: f32,     // moisture taken from each neighbor
  crowd: f32,      // awake neighbors it tolerates
  forage: f32,     // energy a grazer gets from eating it
  _pad: f32,
}

const MAX_WILT_STEPS = 255u;

fn plantSeed(a: u32) -> u32 { return a & 255u; }
fn wiltLeft(a: u32) -> u32 { return a >> 8u; }
fn packPlantA(seed: u32, wilt: u32) -> u32 { return (seed & 255u) | (min(wilt, MAX_WILT_STEPS) << 8u); }

fn plateau(x: f32, range: vec2f, soft: f32) -> f32 {
  return smoothstep(range.x - soft, range.x, x) * (1.0 - smoothstep(range.y, range.y + soft, x));
}

/** Niche fit after Cordonnier et al. 2017: the weakest factor limits the plant. */
fn viability(id: u32, h: f32, slope: f32, m: f32) -> f32 {
  let s = S[id];
  let niche = min(plateau(h, s.height, s.softness), plateau(m, s.moisture, s.softness));
  let flatEnough = 1.0 - smoothstep(s.slopeMax * 0.6, s.slopeMax, slope);
  let dryLand = smoothstep(E.seaLevel, E.seaLevel + 0.03, h);
  return min(niche, min(flatEnough, dryLand));
}

fn asleep(id: u32, t: f32) -> bool { return t < S[id].cold + V.dieBack; }

/** 0..1, how ready a seed is to sprout at t degrees. */
fn warmth(id: u32, t: f32) -> f32 {
  return smoothstep(0.0, 3.0, t - S[id].cold - V.dieBack - V.sprout);
}

struct Pick { id: u32, viability: f32 }

fn bestSpecies(h: f32, slope: f32, m: f32, t: f32) -> Pick {
  var best = Pick(0u, 0.0);
  for (var id = 0u; id < V.speciesCount; id++) {
    let v = min(viability(id, h, slope, m), warmth(id, t));
    if (v > best.viability) { best = Pick(id, v); }
  }
  return best;
}

/** Per-plant timing, jittered from the cell and the plant's own seed. */
struct Lifecycle {
  life: f32,       // lifespan in steps
  growSteps: f32,  // sprout to full size
  bloomStart: f32, // age petals start opening
  bloomSteps: f32, // bud to fully open
  wiltSteps: u32,  // length of the wilt
}

fn lifecycle(cell: vec2u, seed: u32) -> Lifecycle {
  let a = pcg3d(vec3u(cell, seed + 0x5eedu));
  let b = pcg3d(vec3u(cell.yx, seed + 0xb100u));
  let j = vec3f(a >> vec3u(8u)) / 16777216.0;
  let k = vec3f(b >> vec3u(8u)) / 16777216.0;
  var lc: Lifecycle;
  lc.life = f32(V.lifespan) * mix(0.7, 1.3, j.x);
  lc.growSteps = max(2.0, lc.life * mix(0.04, 0.1, j.y));
  lc.bloomStart = lc.growSteps * mix(0.4, 0.9, k.x);
  lc.bloomSteps = max(2.0, lc.life * mix(0.04, 0.12, k.y));
  lc.wiltSteps = u32(clamp(lc.life * mix(0.08, 0.2, j.z), 3.0, f32(MAX_WILT_STEPS)));
  return lc;
}

/** How firmly a plant's roots hold its cell, 0..1; fades over the last wilt steps. */
fn rootHold(cell: vec4u) -> f32 {
  if (cell.r == 0u) { return 0.0; }
  let left = wiltLeft(cell.a);
  let fade = select(1.0, min(f32(left) / 3.0, 1.0), left > 0u);
  return (0.5 + 0.5 * f32(cell.b) / 65535.0) * fade;
}
