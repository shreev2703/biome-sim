// Terrain, water and snow, drawn straight from the simulation fields with no vertex
// buffers: each vertex finds its grid cell from vertex_index.

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<uniform> E: Env;
@group(0) @binding(2) var<uniform> L: LookParams;
@group(0) @binding(3) var height: texture_2d<f32>;
@group(0) @binding(4) var water: texture_2d<f32>;
@group(0) @binding(5) var moisture: texture_2d<f32>;
@group(0) @binding(6) var snow: texture_2d<f32>;
@group(0) @binding(7) var plants: texture_2d<u32>;
@group(0) @binding(8) var rainMul: texture_2d<f32>;
@group(0) @binding(9) var tones: texture_2d_array<f32>;
@group(0) @binding(10) var toneSampler: sampler;
@group(0) @binding(11) var cover: texture_2d<f32>;

const WATER_MIN = 0.004;  // depth below which water is not drawn (a film on a slope)
const WATER_FULL = 0.012; // depth at which water fully covers the ground
const MAX_MESH = 1024u;

const SPECIES_COLORS = array<vec3f, 8>(
  vec3f(0.95, 0.33, 0.38), vec3f(0.98, 0.8, 0.25), vec3f(0.64, 0.45, 0.92), vec3f(0.97, 0.95, 0.9),
  vec3f(0.98, 0.55, 0.2), vec3f(0.35, 0.6, 0.95), vec3f(0.95, 0.5, 0.8), vec3f(0.6, 0.9, 0.5),
);

struct VsOut {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) cell: vec2f,
  @location(2) depth: f32,
}

fn meshStep(n: u32) -> u32 { return max(1u, (n + MAX_MESH - 1u) / MAX_MESH); }

fn shownWater(p: vec2i) -> f32 {
  let bed = loadField(height, p);
  var d = loadField(water, p);
  d = select(0.0, d, d > WATER_MIN);
  return max(d, E.seaLevel - bed); // the sea fills what lies below sea level
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  let n = textureDimensions(height).x;
  let step = meshStep(n);
  let quads = (n - 1u) / step;
  let quad = vi / 6u;
  var offs = array<vec2u, 6>(vec2u(0, 0), vec2u(1, 0), vec2u(0, 1), vec2u(0, 1), vec2u(1, 0), vec2u(1, 1));
  let q = vec2u(quad % quads, quad / quads) + offs[vi % 6u];
  let p = vec2i(min(q * step, vec2u(n - 1u)));

  let depth = max(shownWater(p), 0.0);
  let surface = loadField(height, p) + depth;
  let xz = (vec2f(p) / f32(n - 1u) - 0.5) * E.worldSize;
  let world = vec3f(xz.x, surface * E.heightScale, xz.y);

  var out: VsOut;
  out.clip = C.viewProj * vec4f(world, 1.0);
  out.world = world;
  out.cell = vec2f(p);
  out.depth = depth;
  return out;
}

// ---- Lighting helpers --------------------------------------------------------------

fn bedNormal(p: vec2i) -> vec3f { return gradientNormal(heightGradient(height, p)); }

/** Soft shadow by marching toward the sun over the heightfield. */
fn sunShadow(start: vec3f, sun: vec3f) -> f32 {
  if (L.shadows == 0u || sun.y <= 0.0) { return 1.0; }
  let k = 1.0 / max(E.sunDirNow.w, 0.02);
  var t = 0.35;
  var lit = 1.0;
  let half = E.worldSize * 0.5;
  for (var i = 0; i < 40; i++) {
    let q = start + sun * t;
    if (any(abs(q.xz) > vec2f(half)) || q.y > E.heightScale * 1.05) { break; }
    let ground = sampleField(height, worldToUv(q.xz)) * E.heightScale;
    let d = q.y - ground;
    if (d < 0.0) { return 0.0; }
    lit = min(lit, k * d / t);
    t += max(0.3, t * 0.1);
  }
  return clamp(lit, 0.0, 1.0);
}

/** Ambient occlusion from how far a cell sits below its surroundings, at two scales. */
fn occlusion(p: vec2i) -> f32 {
  let h = loadField(height, p);
  var ao = 0.0;
  for (var s = 0; s < 2; s++) {
    let r = select(3, 10, s == 1) * max(1, gridOf(height) / 512);
    let around = (loadField(height, p + vec2i(r, 0)) + loadField(height, p - vec2i(r, 0)) +
                  loadField(height, p + vec2i(0, r)) + loadField(height, p - vec2i(0, r))) * 0.25;
    ao += max(around - h, 0.0) * E.heightScale / (f32(r) * cellWorld(height)) * select(0.9, 0.5, s == 1);
  }
  return clamp(1.0 - ao, 0.35, 1.0);
}

fn groundAlbedo(uv: vec2f, n: vec3f, h: f32) -> vec3f {
  let slope = 1.0 - n.y;
  let wetness = sampleField(moisture, uv);
  let sand = vec3f(0.82, 0.76, 0.58);
  let rock = vec3f(0.5, 0.47, 0.45);
  var c = mix(E.dryGrass.rgb, E.grass.rgb, smoothstep(0.2, 0.7, wetness));
  c = mix(sand, c, smoothstep(E.seaLevel + 0.004, E.seaLevel + 0.03, h));
  c = mix(c, rock, smoothstep(0.16, 0.3, slope));
  c = mix(c, c * 0.72, smoothstep(0.75, 1.0, wetness)); // damp soil is darker
  return c;
}

fn viewColor(p: vec2i, n: vec3f, h: f32) -> vec3f {
  let v = L.view;
  if (v == 1u) { return vec3f(h); }
  if (v == 2u) { return mix(vec3f(0.85, 0.7, 0.45), vec3f(0.15, 0.35, 0.85), loadField(moisture, p)); }
  if (v == 3u) { return vec3f(gradientSlope(heightGradient(height, p))); }
  if (v == 4u) {
    let t = temperature(E.airTempNow, h, n, E.sunDirNow.xyz);
    return mix(vec3f(0.2, 0.4, 1.0), vec3f(1.0, 0.3, 0.1), clamp((t + 10.0) / 35.0, 0.0, 1.0));
  }
  if (v == 5u) { return mix(vec3f(0.15), vec3f(1.0), clamp(loadField(snow, p) / 0.01, 0.0, 1.0)); }
  if (v == 6u) { return mix(vec3f(0.1), vec3f(0.2, 0.6, 1.0), clamp(loadField(water, p) / 0.02, 0.0, 1.0)); }
  if (v == 7u) { return mix(vec3f(0.95, 0.9, 0.7), vec3f(0.1, 0.3, 0.9), clamp(loadField(rainMul, p) / 3.0, 0.0, 1.0)); }
  let cell = textureLoad(plants, clamp(p, vec2i(0), vec2i(gridOf(height) - 1)), 0);
  var palette = SPECIES_COLORS;
  if (v == 8u) { return select(vec3f(0.2), palette[max(min(cell.r, 8u), 1u) - 1u], cell.r != 0u); }
  if (v == 9u) { return mix(vec3f(0.6, 0.1, 0.1), vec3f(0.1, 0.8, 0.2), f32(cell.b) / 65535.0) * select(0.3, 1.0, cell.r != 0u); }
  return vec3f(loadField(cover, p));
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
  // Bilinear fields and a normal from them, so shading and snow edges are smooth
  // between cells rather than stepped.
  let p = vec2i(round(in.cell));
  let grid = f32(gridOf(height));
  let uv = (in.cell + 0.5) / grid;
  let e = 1.0 / grid;
  let h = sampleField(height, uv);
  let g = vec2f(sampleField(height, uv + vec2f(e, 0.0)) - sampleField(height, uv - vec2f(e, 0.0)),
                sampleField(height, uv + vec2f(0.0, e)) - sampleField(height, uv - vec2f(0.0, e)))
          * E.heightScale / (2.0 * cellWorld(height));
  let n = gradientNormal(g);
  let sun = normalize(E.sunDirNow.xyz);
  let toCam = C.pos - in.world;
  let dist = length(toCam);
  let view = toCam / dist;

  if (L.view != 0u) {
    let lit = 0.55 + 0.45 * max(dot(n, sun), 0.0);
    return vec4f(viewColor(p, n, h) * lit, 1.0);
  }

  var albedo = groundAlbedo(uv, n, h);
  // Snow: the simulated pack, thicker drifts read whiter.
  let snowCover = smoothstep(0.0004, 0.004, sampleField(snow, uv));
  albedo = mix(albedo, vec3f(0.96, 0.97, 1.0), snowCover);

  let bedWorld = vec3f(in.world.x, h * E.heightScale, in.world.z);
  let shadow = sunShadow(bedWorld + n * 0.05, sun);
  let clouds = cloudShadow(bedWorld, E.windOffsetNow, sun);
  let direct = max(dot(n, sun), 0.0) * shadow * clouds;
  let ao = occlusion(p);

  var color: vec3f;
  if (L.stylized != 0u) {
    color = albedo * xtoon(direct, detailDepth(dist)) * mix(0.75, 1.0, ao);
  } else {
    let ambient = mix(vec3f(0.18, 0.16, 0.13), E.sky.rgb * 0.55, n.y * 0.5 + 0.5) * ao;
    color = albedo * (direct * E.light.rgb + ambient);
  }

  // Water: tinted by depth, sky reflection by Fresnel, a sun glint.
  let wcover = smoothstep(WATER_MIN, WATER_FULL, in.depth);
  if (wcover > 0.0) {
    let depthWorld = in.depth * E.heightScale;
    let absorb = exp(-depthWorld * vec3f(1.1, 0.42, 0.28));
    let deep = vec3f(0.05, 0.2, 0.33) * mix(0.6, 1.0, clouds);
    let body = mix(deep, color, absorb);
    let ripple = vec2f(
      valueNoise(in.world.xz * 1.7 + E.realTime * vec2f(0.4, 0.3), 7u),
      valueNoise(in.world.xz * 1.7 - E.realTime * vec2f(0.3, 0.5), 9u)) - 0.5;
    let wn = normalize(vec3f(ripple.x * 0.15, 1.0, ripple.y * 0.15));
    let fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(wn, view), 0.0), 5.0);
    let glint = pow(max(dot(reflect(-sun, wn), view), 0.0), 160.0) * 2.0 * clouds * shadow;
    let surface = mix(body, E.sky.rgb, fresnel) + glint * E.light.rgb;
    color = mix(color, surface, wcover);
  }

  let fog = 1.0 - exp(-max(dist - E.fogStart, 0.0) * E.sky.w);
  color = mix(color, E.sky.rgb, fog);
  return vec4f(color, 1.0);
}
