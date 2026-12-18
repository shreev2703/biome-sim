// Shared environment helpers. Every shader that includes this declares
//   var<uniform> E: Env;
// (Env is generated from sim/climate.ts). Functions here read only E and their arguments.

// ---- Seasons (mirrors sim/season_math.ts) ------------------------------------------

fn advanceSeason(start: f32, elapsed: f32) -> f32 {
  var v = fract(start);
  let lens = E.seasonTicks;
  let year = lens.x + lens.y + lens.z + lens.w;
  if (year <= 0.0 || elapsed <= 0.0) { return v; }
  var left = elapsed - floor(elapsed / year) * year;
  for (var k = 0; k < 5 && left > 0.0; k++) {
    let i = min(3u, u32(floor(v * 4.0)));
    let len = lens[i];
    let end = f32(i + 1u) / 4.0;
    let toEnd = (end - v) * 4.0 * len;
    if (left < toEnd) {
      v += left / (4.0 * len);
      left = 0.0;
    } else {
      v = fract(end);
      left -= toEnd;
    }
  }
  return v;
}

/** Season value (0 spring .. 1) at a tick. */
fn seasonAt(tick: u32) -> f32 {
  if (E.cycling == 0u) { return E.seasonBase; }
  return advanceSeason(E.seasonBase, f32(tick - E.baseTick));
}

struct Blend { i: u32, j: u32, t: f32 }

fn seasonBlend(v: f32) -> Blend {
  let x = fract(v - 0.125) * 4.0;
  let i = u32(floor(x)) % 4u;
  let f = fract(x);
  return Blend(i, (i + 1u) % 4u, f * f * (3.0 - 2.0 * f));
}

fn airTempAt(v: f32) -> f32 {
  let b = seasonBlend(v);
  return mix(E.seasonTemp[b.i], E.seasonTemp[b.j], b.t);
}

fn sunDirAt(v: f32) -> vec3f {
  let b = seasonBlend(v);
  let elev = mix(E.seasonSunElev[b.i], E.seasonSunElev[b.j], b.t);
  return vec3f(cos(elev) * cos(E.sunAzimuth), sin(elev), cos(elev) * sin(E.sunAzimuth));
}

// ---- Terrain helpers -------------------------------------------------------------

fn gridOf(t: texture_2d<f32>) -> i32 { return i32(textureDimensions(t).x); }

fn loadField(t: texture_2d<f32>, p: vec2i) -> f32 {
  let n = gridOf(t);
  return textureLoad(t, clamp(p, vec2i(0), vec2i(n - 1)), 0).r;
}

fn cellWorld(t: texture_2d<f32>) -> f32 { return E.worldSize / f32(gridOf(t)); }

/** dh/dx, dh/dz in world units, central differences. */
fn heightGradient(h: texture_2d<f32>, p: vec2i) -> vec2f {
  let dx = loadField(h, p + vec2i(1, 0)) - loadField(h, p - vec2i(1, 0));
  let dz = loadField(h, p + vec2i(0, 1)) - loadField(h, p - vec2i(0, 1));
  return vec2f(dx, dz) * E.heightScale / (2.0 * cellWorld(h));
}

fn gradientNormal(g: vec2f) -> vec3f { return normalize(vec3f(-g.x, 1.0, -g.y)); }

/** 0 flat, 0.5 at 45 degrees, approaching 1 on cliffs. */
fn gradientSlope(g: vec2f) -> f32 { let t = length(g); return t / (1.0 + t); }

/** Bilinear height at uv in [0, 1]^2. */
fn sampleField(t: texture_2d<f32>, uv: vec2f) -> f32 {
  let p = uv * f32(gridOf(t)) - 0.5;
  let i = vec2i(floor(p));
  let f = fract(p);
  let a = mix(loadField(t, i), loadField(t, i + vec2i(1, 0)), f.x);
  let b = mix(loadField(t, i + vec2i(0, 1)), loadField(t, i + vec2i(1, 1)), f.x);
  return mix(a, b, f.y);
}

fn worldToUv(xz: vec2f) -> vec2f { return xz / E.worldSize + 0.5; }
fn cellToWorld(p: vec2i, n: i32) -> vec2f { return ((vec2f(p) + 0.5) / f32(n) - 0.5) * E.worldSize; }

// Ground temperature in deg C (after Cordonnier et al. 2018): lapse rate with altitude,
// warmer on slopes facing the sun.
const LAPSE = 20.0;
const SUN_WARMTH = 10.0;
fn temperature(air: f32, h: f32, n: vec3f, sun: vec3f) -> f32 {
  return air - LAPSE * h + SUN_WARMTH * (max(dot(n, sun), 0.0) - sun.y);
}

// ---- Clouds and rain ---------------------------------------------------------------

fn windOffsetAt(tick: u32) -> vec2f {
  return E.windOffsetBase + E.windDir * E.cloudDrift * f32(tick - E.baseTick) * E.tickSeconds;
}

/** Cloud cover over a world xz position, 0..1. bias thins the clouds. */
fn cloudDensity(world: vec2f, offset: vec2f, bias: f32) -> f32 {
  let p = (world - offset) * E.cloudScale;
  let warp = fbm(p * 0.5 + offset.yx * E.cloudScale * 0.4, E.seed + 991u);
  let n = fbm(p + warp * 1.5, E.seed + 977u);
  let cutoff = mix(0.8, 0.2, E.cloudCover) + bias;
  let density = smoothstep(cutoff, cutoff + 0.09, n);
  let edge = 1.0 - smoothstep(0.6, 1.0, length(world) / (E.cloudSize * 0.5));
  return density * edge;
}

/** Share of the rain reaching a position: 0 under clear sky, 1 well under a cloud. */
fn rainShare(world: vec2f, offset: vec2f) -> f32 {
  return smoothstep(0.0, 0.3, cloudDensity(world, offset, 0.0));
}

/** Rain at a world position as a multiple of the mean rain rate. */
fn rainFactor(world: vec2f, offset: vec2f) -> f32 {
  if (E.cloudRain == 0.0) { return 1.0; }
  return mix(1.0, rainShare(world, offset) * E.rainGain, E.cloudRain);
}

/** Direct sun left after the clouds, 1 under clear sky. */
fn cloudShadow(world: vec3f, offset: vec2f, sun: vec3f) -> f32 {
  if (E.cloudAlpha <= 0.0) { return 1.0; }
  let cloudY = E.cloudHeight + 0.5 * (E.cloudLayers - 1.0) * E.cloudSpacing;
  let t = (cloudY - world.y) / max(sun.y, 0.05);
  let toCloud = sun.xz * t;
  let reach = length(toCloud);
  let d = cloudDensity(world.xz + toCloud * min(1.0, 30.0 / max(reach, 1e-3)), offset, 0.0);
  return 1.0 - 0.85 * d * E.cloudAlpha;
}
