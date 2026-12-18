// Flowers: a compute pass turns plant cells into instances (frustum culled, sorted into a
// near and a far detail level by screen size), then a procedural mesh is drawn per
// instance from vertex_index alone: stem tube, leaves, petals and a center dome.

struct FlowerShape {
  dims: vec4f,   // scale, stemHeight, stemRadius, stemBend
  leaf: vec4f,   // length, width, droop, count
  petal: vec4f,  // length, width, cup, count
  center: vec4f, // radius, _, _, _
  petalColor: vec4f,
  centerColor: vec4f,
  stemColor: vec4f,
}

struct Instance {
  pos: vec3f,
  species: u32,
  rotation: f32,
  size: f32,
  open: f32, // 0 bud .. 1 fully open; < 0 dormant
  wilt: f32, // 0 healthy .. 1 gone
}

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<uniform> E: Env;
@group(0) @binding(2) var<uniform> L: LookParams;
@group(0) @binding(3) var<storage, read> shapes: array<FlowerShape>;
@group(0) @binding(11) var tones: texture_2d_array<f32>;
@group(0) @binding(12) var toneSampler: sampler;

// ---- Cull ------------------------------------------------------------------------

@group(0) @binding(4) var<uniform> V: VegParams;
@group(0) @binding(5) var<storage, read> S: array<Species>;
@group(0) @binding(6) var plants: texture_2d<u32>;
@group(0) @binding(7) var height: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> args: array<atomic<u32>>; // 2 x drawIndirect
@group(0) @binding(9) var<storage, read_write> nearList: array<Instance>;
@group(0) @binding(10) var<storage, read_write> farList: array<Instance>;

fn visible(center: vec3f, radius: f32) -> bool {
  if (L.culling == 0u) { return true; }
  let m = C.cullViewProj;
  let rows = array<vec4f, 4>(
    vec4f(m[0].x, m[1].x, m[2].x, m[3].x), vec4f(m[0].y, m[1].y, m[2].y, m[3].y),
    vec4f(m[0].z, m[1].z, m[2].z, m[3].z), vec4f(m[0].w, m[1].w, m[2].w, m[3].w));
  // Gribb-Hartmann planes: left, right, bottom, top, near (WebGPU z in [0, 1]), far.
  var planes = array<vec4f, 6>(rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1], rows[2], rows[3] - rows[2]);
  for (var i = 0; i < 6; i++) {
    let pl = planes[i];
    if (dot(pl.xyz, center) + pl.w < -radius * length(pl.xyz)) { return false; }
  }
  return true;
}

@compute @workgroup_size(8, 8)
fn cull(@builtin(global_invocation_id) gid: vec3u) {
  let n = textureDimensions(plants).x;
  if (any(gid.xy >= vec2u(n))) { return; }
  let cell = textureLoad(plants, gid.xy, 0);
  if (cell.r == 0u || L.showPlants == 0u) { return; }
  let id = cell.r - 1u;
  let shape = shapes[id];
  let lc = lifecycle(gid.xy, plantSeed(cell.a));
  let age = f32(cell.g);
  let growth = clamp(age / lc.growSteps, 0.15, 1.0);
  var open = smoothstep(lc.bloomStart, lc.bloomStart + lc.bloomSteps, age);
  let left = wiltLeft(cell.a);
  let wilt = select(0.0, 1.0 - f32(left) / f32(max(lc.wiltSteps, 1u)), left > 0u);
  let viab = f32(cell.b) / 65535.0;
  var size = shape.dims.x * growth * mix(0.6, 1.0, viab) * (1.0 - 0.35 * wilt);

  let p = vec2i(gid.xy);
  let h = loadField(height, p);
  let g = heightGradient(height, p);
  let t = temperature(E.airTempNow, h, gradientNormal(g), E.sunDirNow.xyz);
  if (t < S[id].cold + V.dieBack) { open = -1.0; size *= 0.6; }

  let jitter = vec2f(pcg3d(vec3u(gid.xy, 0xf10eu)).xy >> vec2u(8u)) / 16777216.0;
  let cellSize = E.worldSize / f32(n);
  let xz = cellToWorld(p, i32(n)) + (jitter - 0.5) * cellSize * 0.8;
  let ground = sampleField(height, worldToUv(xz)) * E.heightScale;

  var inst: Instance;
  inst.pos = vec3f(xz.x, ground, xz.y);
  inst.species = id;
  inst.rotation = jitter.x * 6.2831853 + jitter.y * 3.0;
  inst.size = size;
  inst.open = open;
  inst.wilt = wilt;

  let radius = size * (shape.dims.y * 0.6 + 0.35);
  let center = inst.pos + vec3f(0.0, radius, 0.0);
  if (!visible(center, radius)) { return; }
  let pixels = 2.0 * radius * C.pixelScale / max(distance(center, C.pos), 0.01);
  if (pixels < 0.6) { return; }
  if (L.detailLevels != 0u && pixels < L.farPixels) {
    farList[atomicAdd(&args[5], 1u)] = inst;
  } else {
    nearList[atomicAdd(&args[1], 1u)] = inst;
  }
}

// ---- Draw ------------------------------------------------------------------------

@group(1) @binding(0) var<storage, read> instances: array<Instance>;

override STEM_U: u32 = 5u;
override STEM_V: u32 = 4u;
override LEAF_U: u32 = 3u;
override PETAL_U: u32 = 2u;
override CENTER_SEG: u32 = 8u;
override FAR: bool = false;
const MAX_LEAVES = 2u;
const MAX_PETALS = 10u;

struct Vertex { pos: vec3f, normal: vec3f, color: vec3f, ok: bool }

fn corner(i: u32) -> vec2f {
  var c = array<vec2f, 6>(vec2f(0, 0), vec2f(1, 0), vec2f(0, 1), vec2f(0, 1), vec2f(1, 0), vec2f(1, 1));
  return c[i];
}

fn stemPoint(t: f32, s: FlowerShape) -> vec3f { return vec3f(s.dims.w * t * t, t * s.dims.y, 0.0); }

fn stem(q: u32, c: vec2f, s: FlowerShape) -> Vertex {
  let iu = q / STEM_V;
  let iv = q % STEM_V;
  let t = (f32(iu) + c.x) / f32(STEM_U);
  let a = (f32(iv) + c.y) / f32(STEM_V) * 6.2831853;
  let tangent = normalize(vec3f(2.0 * s.dims.w * t, s.dims.y, 0.0));
  let side = normalize(cross(tangent, vec3f(0.0, 0.0, 1.0)));
  let ring = cos(a) * side + sin(a) * vec3f(0.0, 0.0, 1.0);
  let r = s.dims.z * (1.0 - 0.4 * t);
  return Vertex(stemPoint(t, s) + ring * r, ring, s.stemColor.rgb, true);
}

fn leafPart(q: u32, c: vec2f, s: FlowerShape) -> Vertex {
  let k = q / (LEAF_U * 2u);
  let r = q % (LEAF_U * 2u);
  let half = r / LEAF_U;
  let u = r % LEAF_U;
  if (f32(k) >= s.leaf.w) { return Vertex(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), false); }
  let attach = 0.2 + 0.25 * f32(k);
  let phi = f32(k) * 2.4 + 0.5;
  let d = vec3f(cos(phi), 0.0, sin(phi));
  let along = (f32(u) + c.x) / f32(LEAF_U);
  let len = s.leaf.x;
  let center = stemPoint(attach, s) + d * along * len + vec3f(0.0, 0.25 * along * len - s.leaf.z * along * along, 0.0);
  let width = s.leaf.y * sin(3.14159 * along) * (1.0 - 0.3 * along);
  let side = normalize(cross(d, vec3f(0.0, 1.0, 0.0)));
  let across = select(-c.y, c.y, half == 1u);
  let p = center + side * across * width * 0.5 + vec3f(0.0, abs(across) * width * 0.15, 0.0);
  let normal = normalize(cross(side, d + vec3f(0.0, -2.0 * s.leaf.z * along, 0.0)));
  return Vertex(p, normal, s.stemColor.rgb * 1.1, true);
}

fn petalPart(q: u32, c: vec2f, s: FlowerShape, inst: Instance) -> Vertex {
  let k = q / (PETAL_U * 2u);
  let r = q % (PETAL_U * 2u);
  let half = r / PETAL_U;
  let u = r % PETAL_U;
  if (f32(k) >= s.petal.w || inst.open < 0.0) { return Vertex(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), false); }
  let phi = 6.2831853 * f32(k) / s.petal.w;
  let radial = vec3f(cos(phi), 0.0, sin(phi));
  let up = vec3f(0.0, 1.0, 0.0);
  let elevation = mix(1.35, 0.25 - s.petal.z * 0.5, inst.open) - inst.wilt * 1.3;
  let axis = cos(elevation) * radial + sin(elevation) * up;
  let along = (f32(u) + c.x) / f32(PETAL_U);
  let len = s.petal.x;
  let top = stemPoint(1.0, s);
  let width = s.petal.y * pow(sin(3.14159 * min(along * 1.1, 1.0)), 0.8);
  let side = vec3f(-sin(phi), 0.0, cos(phi));
  let across = select(-c.y, c.y, half == 1u);
  var p = top + axis * along * len + side * across * width * 0.5;
  p.y += s.petal.z * abs(across) * width * 0.3 * inst.open;
  let normal = normalize(cross(side, axis));
  let brown = vec3f(0.45, 0.32, 0.18);
  return Vertex(p, normal, mix(s.petalColor.rgb, brown, inst.wilt * 0.8), true);
}

fn centerPart(q: u32, c: vec2f, s: FlowerShape, inst: Instance) -> Vertex {
  if (inst.open < 0.0) { return Vertex(vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), false); }
  let a = (f32(q) + c.x) / f32(CENTER_SEG) * 6.2831853;
  let rim = s.center.x * mix(0.5, 1.0, inst.open);
  let ring = vec3f(cos(a), 0.0, sin(a));
  let p = stemPoint(1.0, s) + ring * rim * (1.0 - c.y) + vec3f(0.0, c.y * 0.5 * s.center.x + 0.01, 0.0);
  let normal = normalize(ring * 0.5 + vec3f(0.0, 1.0, 0.0));
  return Vertex(p, normal, s.centerColor.rgb, true);
}

struct VsOut {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec3f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  let inst = instances[ii];
  let s = shapes[inst.species];
  let q = vi / 6u;
  let c = corner(vi % 6u);

  let nStem = STEM_U * STEM_V;
  let nLeaf = MAX_LEAVES * LEAF_U * 2u;
  let nPetal = MAX_PETALS * PETAL_U * 2u;
  var v: Vertex;
  if (q < nStem) { v = stem(q, c, s); }
  else if (q < nStem + nLeaf) { v = leafPart(q - nStem, c, s); }
  else if (q < nStem + nLeaf + nPetal) { v = petalPart(q - nStem - nLeaf, c, s, inst); }
  else { v = centerPart(q - nStem - nLeaf - nPetal, c, s, inst); }

  var out: VsOut;
  if (!v.ok) {
    out.clip = vec4f(0.0, 0.0, 2.0, 1.0); // outside the clip volume
    return out;
  }
  let cr = cos(inst.rotation);
  let sr = sin(inst.rotation);
  let rot = mat3x3f(vec3f(cr, 0.0, -sr), vec3f(0.0, 1.0, 0.0), vec3f(sr, 0.0, cr));
  var local = rot * v.pos * inst.size;
  // Wind: the higher a point, the further it sways; gusts travel downwind.
  let phase = dot(inst.pos.xz, E.windDir) * 0.35 - E.realTime * 2.2 + inst.rotation;
  let sway = E.windStrength * 0.12 * local.y * local.y * (0.6 + 0.4 * sin(phase));
  local += vec3f(E.windDir.x, 0.0, E.windDir.y) * sway;
  let world = inst.pos + local;

  out.clip = C.viewProj * vec4f(world, 1.0);
  out.world = world;
  out.normal = rot * v.normal;
  out.color = select(v.color, mix(v.color, vec3f(1.0, 0.0, 1.0), 0.6), FAR && L.tintFar != 0u);
  return out;
}

@fragment
fn fs(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  var n = normalize(in.normal);
  if (!front) { n = -n; }
  let sun = normalize(E.sunDirNow.xyz);
  let toCam = C.pos - in.world;
  let dist = length(toCam);
  let clouds = cloudShadow(in.world, E.windOffsetNow, sun);
  let direct = (0.35 + 0.65 * abs(dot(n, sun))) * clouds;
  var color: vec3f;
  if (L.stylized != 0u) {
    color = in.color * xtoon(direct, detailDepth(dist));
  } else {
    color = in.color * (direct * E.light.rgb * 0.9 + E.sky.rgb * 0.35);
  }
  let fog = 1.0 - exp(-max(dist - E.fogStart, 0.0) * E.sky.w);
  return vec4f(mix(color, E.sky.rgb, fog), 1.0);
}
