// Weather, one pass per tick: where the clouds rain, and the snow pack.
// Snow after Cordonnier et al. 2018, stored as the water it holds; snowfall is held back
// from the ground and melt returns it, both through the meltWater field erosion reads.
// Env, TickState, WeatherParams, noise and env helpers are prepended by weather.ts.

@group(0) @binding(0) var<uniform> E: Env;
@group(0) @binding(1) var<storage, read> T: TickState;
@group(0) @binding(2) var<uniform> W: WeatherParams;
@group(0) @binding(3) var height: texture_2d<f32>;
@group(0) @binding(4) var snow: texture_storage_2d<r32float, read_write>;
@group(0) @binding(5) var rainMulOut: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var meltOut: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = gridOf(height);
  let p = vec2i(gid.xy);
  if (any(p >= vec2i(n))) { return; }

  let tick = T.tick;
  let world = cellToWorld(p, n);
  let factor = rainFactor(world, windOffsetAt(tick));
  textureStore(rainMulOut, p, vec4f(factor, 0.0, 0.0, 0.0));

  var pack = textureLoad(snow, p).r;
  var stored = 0.0;
  var melted = 0.0;
  let dt = E.tickSeconds;

  if (W.snowOn != 0u) {
    let h = loadField(height, p);
    let g = heightGradient(height, p);
    let season = seasonAt(tick);
    let t = temperature(airTempAt(season), h, gradientNormal(g), sunDirAt(season));

    let frozen = 1.0 - smoothstep(-1.0, 1.0, t);
    let sticks = 1.0 - smoothstep(0.55, 0.85, gradientSlope(g)); // cliffs stay bare
    if (frozen * sticks > 0.0 && pack < W.maxSnow) {
      stored = min(E.rainRate * factor * dt * frozen * sticks, W.maxSnow - pack);
    }
    // Patchy, so it melts in patches, the same size in world units on any grid.
    let patchy = 0.6 + 0.8 * valueNoise(vec2f(p) * 0.08 * 512.0 / f32(n), E.seed + 31u);
    melted = min(pack + stored, W.melt * max(t, 0.0) * patchy * dt);
    if (h <= E.seaLevel) { melted = pack + stored; } // nothing settles on the sea
    pack += stored - melted;
  } else {
    melted = pack; // snow switched off: what is left melts at once
    pack = 0.0;
  }

  textureStore(snow, p, vec4f(pack, 0.0, 0.0, 0.0));
  textureStore(meltOut, p, vec4f((melted - stored) / dt, 0.0, 0.0, 0.0));
}
