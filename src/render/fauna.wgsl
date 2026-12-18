// Animals: one low-poly body and head per agent slot, built from vertex_index.

struct Agent {
  pos: vec2f,
  heading: f32,
  speed: f32,
  energy: f32,
  age: f32,
  kind: u32,
  generation: u32,
  lineage: u32,
  lastEnergy: f32,
  memory: vec2f,
}

struct FaunaLook { colorBy: u32, scale: f32, selected: u32, _pad: u32 }

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<uniform> E: Env;
@group(0) @binding(2) var<uniform> FL: FaunaLook;
@group(0) @binding(3) var<storage, read> agents: array<Agent>;
@group(0) @binding(4) var<storage, read> alive: array<u32>;
@group(0) @binding(5) var height: texture_2d<f32>;

const KIND_COLORS = array<vec3f, 2>(vec3f(0.86, 0.7, 0.48), vec3f(0.38, 0.22, 0.2));

struct VsOut {
  @builtin(position) clip: vec4f,
  @location(0) color: vec3f,
  @location(1) normal: vec3f,
  @location(2) world: vec3f,
}

fn hue(h: f32) -> vec3f {
  return clamp(abs(fract(h + vec3f(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
}

// Octahedron: 8 faces x 3 vertices.
fn octa(v: u32) -> vec3f {
  var axes = array<vec3f, 6>(vec3f(1, 0, 0), vec3f(-1, 0, 0), vec3f(0, 1, 0), vec3f(0, -1, 0), vec3f(0, 0, 1), vec3f(0, 0, -1));
  let face = v / 3u;
  let k = v % 3u;
  let sx = select(0u, 1u, (face & 1u) != 0u);
  let sy = select(2u, 3u, (face & 2u) != 0u);
  let sz = select(4u, 5u, (face & 4u) != 0u);
  // Keep winding consistent by swapping two corners on odd-parity faces.
  let parity = (face & 1u) ^ ((face >> 1u) & 1u) ^ ((face >> 2u) & 1u);
  var ids = array<u32, 3>(sx, sy, sz);
  if (parity == 1u) { ids = array<u32, 3>(sx, sz, sy); }
  return axes[ids[k]];
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  var out: VsOut;
  if (alive[ii] != 1u) {
    out.clip = vec4f(0.0, 0.0, 2.0, 1.0);
    return out;
  }
  let a = agents[ii];
  let part = vi / 24u; // 0 body, 1 head
  let corner = octa(vi % 24u);
  let size = select(0.32, 0.5, a.kind == 1u) * FL.scale;
  var local: vec3f;
  if (part == 0u) {
    local = corner * vec3f(1.0, 0.55, 0.5) * size;
  } else {
    local = corner * 0.38 * size + vec3f(0.95 * size, 0.35 * size, 0.0);
  }
  let bob = abs(sin(a.age * 0.35 + f32(ii))) * min(a.speed * 6.0, 1.0) * 0.12 * size;
  let c = cos(a.heading);
  let s = sin(a.heading);
  // Local +x is the heading direction (x, z) = (cos, sin).
  let rotated = vec3f(local.x * c - local.z * s, local.y, local.x * s + local.z * c);
  let n = normalize(vec3f(corner.x * c - corner.z * s, corner.y, corner.x * s + corner.z * c));
  let ground = sampleField(height, worldToUv(a.pos)) * E.heightScale;
  let world = vec3f(a.pos.x, ground + size * 0.6 + bob, a.pos.y) + rotated;

  var color = KIND_COLORS[a.kind];
  if (FL.colorBy == 1u) {
    let h = f32(pcg3d(vec3u(a.lineage, 77u, 3u)).x >> 8u) / 16777216.0;
    color = mix(hue(h), color, 0.25);
  } else if (FL.colorBy == 2u) {
    color = mix(vec3f(0.9, 0.15, 0.1), vec3f(0.15, 0.85, 0.3), clamp(a.energy, 0.0, 1.0));
  } else if (FL.colorBy == 3u) {
    color = hue(fract(f32(a.generation) * 0.031));
  }
  if (part == 1u) { color *= 0.85; }
  if (ii == FL.selected) { color = mix(color, vec3f(1.0, 1.0, 0.2), 0.7); }

  out.clip = C.viewProj * vec4f(world, 1.0);
  out.color = color;
  out.normal = n;
  out.world = world;
  return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
  let sun = normalize(E.sunDirNow.xyz);
  let n = normalize(in.normal);
  let shade = cloudShadow(in.world, E.windOffsetNow, sun);
  let light = 0.4 + 0.6 * max(dot(n, sun), 0.0) * shade;
  var color = in.color * light * E.light.rgb;
  let dist = distance(in.world, C.pos);
  let fog = 1.0 - exp(-max(dist - E.fogStart, 0.0) * E.sky.w);
  return vec4f(mix(color, E.sky.rgb, fog), 1.0);
}
