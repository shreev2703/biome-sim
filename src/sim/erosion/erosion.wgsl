// Hydraulic + thermal erosion on a square heightfield.
//
// Water: virtual-pipe shallow-water model (O'Brien & Hodgins 1995; Mei, Decaudin & Hu,
// "Fast Hydraulic Erosion Simulation and Visualization on GPU", PG 2007).
// Sediment: capacity-based pickup / deposit (Mei et al. 2007), carried with the water
// flux so total soil + sediment is conserved. Thermal: talus-angle slippage
// (Musgrave et al. 1989; Jako & Toth 2011) plus linear soil creep.
//
// The ErosionParams struct `P` and the noise functions are prepended by erosion.ts.
//
// State texel: r = bed height b, g = water depth d, b = suspended sediment s (all in
// normalized height units). Flux texel: outflow per side, indexed by SIDE_*.

@group(0) @binding(0) var<uniform> P: ErosionParams;
@group(0) @binding(1) var stateIn: texture_2d<f32>;
@group(0) @binding(2) var stateOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var fluxIn: texture_2d<f32>;
@group(0) @binding(4) var fluxOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var velIn: texture_2d<f32>;
@group(0) @binding(6) var velOut: texture_storage_2d<rg32float, write>;
// Inputs from other modules: vegetation cover in [0, 1] (roots hold soil), a rain
// multiplier from the clouds (1 = the mean rate) and snow melt minus snowfall held back,
// in depth per sim second.
@group(0) @binding(7) var cover: texture_2d<f32>;
@group(0) @binding(8) var rainMul: texture_2d<f32>;
@group(0) @binding(13) var meltWater: texture_2d<f32>;
// Shared outputs read by other modules and the renderer.
@group(0) @binding(9) var heightOut: texture_storage_2d<r32float, write>;
@group(0) @binding(10) var moistureOut: texture_storage_2d<r32float, write>;
@group(0) @binding(11) var wet: texture_storage_2d<r32float, read_write>;     // EMA of water depth
@group(0) @binding(12) var display: texture_storage_2d<r32float, read_write>; // smoothed depth for drawing

const SIDE_L = 0u; // -x
const SIDE_R = 1u; // +x
const SIDE_D = 2u; // -y
const SIDE_U = 3u; // +y
fn offset(side: u32) -> vec2i {
  var o = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
  return o[side];
}

fn dims() -> vec2i { return vec2i(textureDimensions(stateIn)); }
fn inside(q: vec2i) -> bool { return all(q >= vec2i(0)) && all(q < dims()); }
fn isEdge(p: vec2i) -> bool { return any(p == vec2i(0)) || any(p == dims() - 1); }
fn opposite(side: u32) -> u32 { return side ^ 1u; }

// ---------------------------------------------------------------------------------------
// Initial terrain: domain-warped fBm, ridged multifractal on the high ground, and an
// island mask with a noisy coast so every edge ends below sea level.

@compute @workgroup_size(8, 8)
fn generate(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (!inside(p)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dims());
  let seed = P.seed * 7919u;

  let q0 = (uv - 0.5) * 4.0;
  let warp = vec2f(fbm(q0 * 0.7 + 3.1, seed + 11u), fbm(q0 * 0.7 - 5.7, seed + 23u)) - 0.5;
  let q = q0 + 1.6 * warp;

  let base = fbm(q, seed);
  let peaks = ridged(q * 0.9 + 7.0, seed);
  var h = mix(base * 0.7, peaks, smoothstep(0.42, 0.72, base));

  let r = length(uv - 0.5) * 2.0 + 0.3 * (fbm(q0 * 1.3 + 11.0, seed + 37u) - 0.5);
  h *= 1.0 - smoothstep(0.55, 1.0, r);
  h = pow(clamp((h - 0.1) / 0.75, 0.0, 1.0), 1.35);

  textureStore(stateOut, p, vec4f(h, 0.0, 0.0, 0.0));
  textureStore(fluxOut, p, vec4f(0.0));
  textureStore(velOut, p, vec4f(0.0));
  textureStore(heightOut, p, vec4f(h, 0.0, 0.0, 0.0));
  textureStore(moistureOut, p, vec4f(clamp(P.baseline * moistureBaseline(uv, h), 0.0, 1.0), 0.0, 0.0, 0.0));
  textureStore(wet, p, vec4f(0.0));
  textureStore(display, p, vec4f(0.0));
}

// ---------------------------------------------------------------------------------------
// 1. Outflow flux. Each pipe accelerates with the water-surface height difference.
// Past the map edge is open sea at P.seaLevel (or level ground where the bed is higher),
// so water and sediment can leave.

const DEEP_FRICTION = 0.4; // flux lost per sim second in deep water, damps lake sloshing

@compute @workgroup_size(8, 8)
fn flux(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (!inside(p)) { return; }

  let me = textureLoad(stateIn, p, 0);
  let surface = me.r + me.g;
  let friction = DEEP_FRICTION * smoothstep(0.015, 0.03, me.g);
  var f = textureLoad(fluxIn, p, 0) * exp(-friction * P.dt);

  for (var side = 0u; side < 4u; side++) {
    let q = p + offset(side);
    var other = max(P.seaLevel, me.r);
    if (inside(q)) {
      let nb = textureLoad(stateIn, q, 0);
      other = nb.r + nb.g;
    }
    f[side] = max(0.0, f[side] + P.dt * P.pipeCoeff * (surface - other));
  }

  // Never send more water than the cell holds.
  let total = f.x + f.y + f.z + f.w;
  if (total > 0.0) {
    f *= min(1.0, me.g * P.cellSize * P.cellSize / (total * P.dt));
  }
  textureStore(fluxOut, p, f);
}

// ---------------------------------------------------------------------------------------
// 2. Water and sediment update, velocity field, rain and evaporation.

// Sediment a neighbor sends us: its concentration s/d times the volume it pipes our way.
fn sedimentFrom(q: vec2i, volume: f32, area: f32) -> f32 {
  let nb = textureLoad(stateIn, q, 0);
  if (nb.g <= 1e-6 || volume <= 0.0) { return 0.0; }
  return nb.b * min(volume / (area * nb.g), 1.0);
}

@compute @workgroup_size(8, 8)
fn water(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (!inside(p)) { return; }

  let me = textureLoad(stateIn, p, 0);
  let out = textureLoad(fluxIn, p, 0);
  let area = P.cellSize * P.cellSize;

  var inflow = vec4f(0.0); // inflow[side] = what the neighbor on that side sends us
  var sediment = me.b;
  for (var side = 0u; side < 4u; side++) {
    let q = p + offset(side);
    if (inside(q)) {
      inflow[side] = textureLoad(fluxIn, q, 0)[opposite(side)];
      sediment += sedimentFrom(q, inflow[side] * P.dt, area);
    }
  }
  let outSum = out.x + out.y + out.z + out.w;
  if (me.g > 1e-6) {
    sediment -= me.b * min(outSum * P.dt / (area * me.g), 1.0);
  }

  let inSum = inflow.x + inflow.y + inflow.z + inflow.w;
  var depth = max(0.0, me.g + P.dt * (inSum - outSum) / area);

  // Velocity from the average flux through the cell (Mei et al. eq. 8-9).
  let dMean = 0.5 * (me.g + depth);
  var vel = vec2f(0.0);
  if (dMean > 1e-3) {
    vel.x = ((inflow[SIDE_L] - out[SIDE_L]) + (out[SIDE_R] - inflow[SIDE_R])) * 0.5;
    vel.y = ((inflow[SIDE_D] - out[SIDE_D]) + (out[SIDE_U] - inflow[SIDE_U])) * 0.5;
    vel /= P.cellSize * dMean;
  }
  // CFL clamp: shallow cells would otherwise get speeds ~ 1/d.
  let maxSpeed = P.cellSize / P.dt;
  let speed = length(vel);
  if (speed > maxSpeed) { vel *= maxSpeed / speed; }

  // Rain and melt in, evaporation out.
  depth = max(0.0, depth + (P.rainRate * textureLoad(rainMul, p, 0).r + textureLoad(meltWater, p, 0).r) * P.dt);
  depth *= max(0.0, 1.0 - P.evaporation * P.dt);

  // The sea refills edge cells up to sea level; sea water carries no sediment.
  if (isEdge(p)) { depth = max(depth, P.seaLevel - me.r); }

  textureStore(stateOut, p, vec4f(me.r, depth, max(sediment, 0.0), 0.0));
  textureStore(velOut, p, vec4f(vel, 0.0, 0.0));
}

// ---------------------------------------------------------------------------------------
// 3. Erosion and deposition toward the local carrying capacity.

@compute @workgroup_size(8, 8)
fn erode(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (!inside(p)) { return; }

  let me = textureLoad(stateIn, p, 0);
  let speed = length(textureLoad(velIn, p, 0).xy);

  // Bed slope from central differences; past the edge counts as level.
  var nb = vec4f(me.r);
  for (var side = 0u; side < 4u; side++) {
    let q = p + offset(side);
    if (inside(q)) { nb[side] = textureLoad(stateIn, q, 0).r; }
  }
  let grad = vec2f(nb[SIDE_R] - nb[SIDE_L], nb[SIDE_U] - nb[SIDE_D]) * P.heightScale / (2.0 * P.cellSize);
  let sinSlope = max(length(grad) / sqrt(1.0 + dot(grad, grad)), P.minSlope);

  // A thin film carries little: capacity ramps in over the first fullDepth of water.
  let depthFactor = clamp(me.g / P.fullDepth, 0.0, 1.0);
  let capacity = P.capacity * sinSlope * speed * depthFactor;

  // Roots: vegetation cover over the 3x3 neighborhood slows pickup (not deposition).
  var roots = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      roots += textureLoad(cover, clamp(p + vec2i(dx, dy), vec2i(0), dims() - 1), 0).r;
    }
  }
  let held = P.rootHold * clamp(roots / 9.0, 0.0, 1.0);

  var bed = me.r;
  var sediment = me.b;
  if (capacity > sediment) {
    let amount = min(P.pickup * (1.0 - held) * (capacity - sediment) * P.dt, bed);
    bed -= amount;
    sediment += amount;
  } else {
    let amount = P.deposit * (sediment - capacity) * P.dt;
    bed += amount;
    sediment -= amount;
  }
  textureStore(stateOut, p, vec4f(max(bed, 0.0), me.g, sediment, 0.0));
}

// ---------------------------------------------------------------------------------------
// 4. Thermal erosion and soil creep. Each neighbor pair exchanges a symmetric amount,
// so one pass conserves mass exactly (up to float rounding). Nothing crosses the edge.

@compute @workgroup_size(8, 8)
fn thermal(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (!inside(p)) { return; }

  let me = textureLoad(stateIn, p, 0);
  var change = 0.0;
  for (var side = 0u; side < 4u; side++) {
    let q = p + offset(side);
    if (!inside(q)) { continue; }
    let diff = me.r - textureLoad(stateIn, q, 0).r;
    let excess = abs(diff) - P.talus;
    if (excess > 0.0) { change -= sign(diff) * P.slideRate * excess * P.dt * 0.5; }
    change -= P.creep * diff * P.dt * 0.5;
  }
  textureStore(stateOut, p, vec4f(max(me.r + change, 0.0), me.g, me.b, 0.0));
}

// ---------------------------------------------------------------------------------------
// 5. Shared fields: height, moisture, and the smoothed water depth for drawing.
// Runs every tick, with rates in sim time, so results do not depend on frame rate.

// Moisture before any water has flowed: wetter in the lowlands, patchy with noise.
fn moistureBaseline(uv: vec2f, h: f32) -> f32 {
  return 0.55 * (1.0 - h) + 0.45 * fbm(uv * 9.0, P.seed * 7919u + 53u) - 0.2;
}

@compute @workgroup_size(8, 8)
fn publish(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (!inside(p)) { return; }

  let cell = textureLoad(stateIn, p, 0);
  textureStore(heightOut, p, vec4f(cell.r, 0.0, 0.0, 0.0));

  // Moisture: a terrain baseline (lowland and noise) plus a running average of water.
  let k = 1.0 - exp(-P.dt / P.moistureTau);
  let wetNow = clamp(cell.g * P.moistureScale, 0.0, 1.0);
  let ema = mix(textureLoad(wet, p).r, wetNow, k);
  textureStore(wet, p, vec4f(ema, 0.0, 0.0, 0.0));

  let uv = (vec2f(id.xy) + 0.5) / vec2f(dims());
  textureStore(moistureOut, p, vec4f(clamp(P.baseline * moistureBaseline(uv, cell.r) + ema, 0.0, 1.0), 0.0, 0.0, 0.0));

  // The depth at a shoreline flickers step to step; drawn raw, the shore shimmers.
  let kd = 1.0 - exp(-P.dt / P.displayTau);
  let shown = mix(textureLoad(display, p).r, cell.g, kd);
  textureStore(display, p, vec4f(shown, 0.0, 0.0, 0.0));
}
