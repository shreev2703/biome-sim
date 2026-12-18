// Sky dome, cloud layers and falling rain or snow.

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<uniform> E: Env;
@group(0) @binding(2) var height: texture_2d<f32>;

fn fogged(color: vec3f, dist: f32) -> vec3f {
  let fog = 1.0 - exp(-max(dist - E.fogStart, 0.0) * E.sky.w);
  return mix(color, E.sky.rgb, fog);
}

// ---- Sky: a full-screen triangle at the far plane ---------------------------------

struct SkyOut { @builtin(position) clip: vec4f, @location(0) ndc: vec2f }

@vertex
fn skyVs(@builtin(vertex_index) vi: u32) -> SkyOut {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  return SkyOut(vec4f(p, 1.0, 1.0), p);
}

@fragment
fn skyFs(in: SkyOut) -> @location(0) vec4f {
  let far = C.invViewProj * vec4f(in.ndc, 1.0, 1.0);
  let dir = normalize(far.xyz / far.w - C.pos);
  let sun = normalize(E.sunDirNow.xyz);
  let up = clamp(dir.y, -1.0, 1.0);
  let zenith = E.sky.rgb * vec3f(0.62, 0.78, 1.0);
  var color = mix(E.sky.rgb, zenith, smoothstep(0.0, 0.6, up));
  color = mix(color, E.sky.rgb * 0.85, smoothstep(0.0, -0.3, up));
  let s = max(dot(dir, sun), 0.0);
  color += E.light.rgb * (pow(s, 900.0) * 3.0 + pow(s, 12.0) * 0.18);
  return vec4f(color, 1.0);
}

// ---- Clouds: stacked translucent layers ---------------------------------------------

struct CloudOut {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) @interpolate(flat) layer: u32,
}

@vertex
fn cloudVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) layer: u32) -> CloudOut {
  var c = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));
  let xz = c[vi] * E.cloudSize * 0.5;
  let y = E.cloudHeight + f32(layer) * E.cloudSpacing;
  let world = vec3f(xz.x, y, xz.y);
  return CloudOut(C.viewProj * vec4f(world, 1.0), world, layer);
}

@fragment
fn cloudFs(in: CloudOut) -> @location(0) vec4f {
  let mid = 0.5 * (E.cloudLayers - 1.0);
  let bias = abs(f32(in.layer) - mid) * 0.06; // outer layers are thinner
  let d = cloudDensity(in.world.xz, E.windOffsetNow, bias);
  if (d <= 0.002) { discard; }
  let sun = normalize(E.sunDirNow.xyz);
  // Thicker cloud is darker underneath; the top layer catches the light.
  let top = f32(in.layer) / max(E.cloudLayers - 1.0, 1.0);
  let lit = mix(0.62, 1.0, top) * mix(1.0, 0.75, d) + 0.12 * sun.y;
  let color = fogged(mix(E.sky.rgb, vec3f(1.0), 0.55) * lit * E.light.rgb, distance(in.world, C.pos) * 0.5);
  let a = d * E.cloudAlpha / max(E.cloudLayers * 0.6, 1.0);
  return vec4f(color * a, a); // premultiplied
}

// ---- Precipitation: streaks (rain) or flakes (snow) around the camera --------------

const BOX = 36.0;

struct DropOut {
  @builtin(position) clip: vec4f,
  @location(0) alpha: f32,
  @location(1) uv: vec2f,
}

@vertex
fn dropVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> DropOut {
  var out: DropOut;
  let h = vec3f(pcg3d(vec3u(ii, 0xd209u, 17u)) >> vec3u(8u)) / 16777216.0;
  let snowing = E.precipitation > 0.5;
  let fall = select(22.0, 1.6, snowing);
  let t = E.realTime;
  // Each particle lives in a box that follows the camera; positions wrap.
  var local = h * BOX - vec3f(BOX * 0.5, 0.0, BOX * 0.5);
  local.y = BOX - fract(h.y + t * fall / BOX) * BOX;
  let wind = vec2f(E.windDir) * E.windStrength * select(3.0, 1.2, snowing);
  local.x += wind.x * (BOX - local.y) / fall;
  local.z += wind.y * (BOX - local.y) / fall;
  if (snowing) {
    local.x += sin(t * 1.3 + h.x * 40.0) * 0.4;
    local.z += cos(t * 1.1 + h.z * 40.0) * 0.4;
  }
  let anchor = floor(C.pos / BOX) * BOX;
  var world = anchor + vec3f(local.x, 0.0, local.z);
  world = vec3f(fract((world.x - C.pos.x) / BOX + 0.5) * BOX - BOX * 0.5 + C.pos.x,
                C.pos.y - BOX * 0.5 + local.y,
                fract((world.z - C.pos.z) / BOX + 0.5) * BOX - BOX * 0.5 + C.pos.z);

  // Only under rain clouds, and never below the ground.
  let share = select(rainShare(world.xz, E.windOffsetNow), 1.0, E.cloudRain == 0.0);
  let ground = sampleField(height, worldToUv(world.xz)) * E.heightScale;
  if (E.cloudAlpha <= 0.0 || share < 0.05 || world.y < ground || any(abs(world.xz) > vec2f(E.worldSize * 0.5)) || world.y > E.cloudHeight) {
    out.clip = vec4f(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  var c = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));
  let corner = c[vi];
  let toCam = normalize(C.pos - world);
  var along = select(normalize(vec3f(wind.x, -fall, wind.y)), vec3f(0.0, 1.0, 0.0), snowing);
  let side = normalize(cross(along, toCam));
  if (snowing) { along = normalize(cross(toCam, side)); }
  let len = select(0.45, 0.06, snowing);
  let wid = select(0.012, 0.06, snowing);
  let p = world + along * corner.y * len + side * corner.x * wid;
  out.clip = C.viewProj * vec4f(p, 1.0);
  let dist = distance(p, C.pos);
  out.alpha = share * select(0.35, 0.8, snowing) * (1.0 - smoothstep(BOX * 0.3, BOX * 0.5, dist));
  out.uv = corner;
  return out;
}

@fragment
fn dropFs(in: DropOut) -> @location(0) vec4f {
  let snowing = E.precipitation > 0.5;
  let r = select(abs(in.uv.x), length(in.uv), snowing);
  let a = in.alpha * (1.0 - smoothstep(0.3, 1.0, r));
  let color = select(vec3f(0.75, 0.8, 0.88), vec3f(1.0), snowing);
  return vec4f(color * a, a);
}
