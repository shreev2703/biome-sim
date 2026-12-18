// Fauna: grazers and predators with evolving neural brains, all on the GPU.
//
// Each tick:  hashClear -> hashCount -> hashScan -> hashScatter  (spatial grid, counting sort)
//             update   (sense, think, move, eat, hunt, learn, starve, age)
//             settle   (dead slots back to the free list, newborns become active)
//             breed    (well-fed adults split their energy with a mutated child)
//
// Energy: metabolic cost scales with body mass^0.75 (Kleiber's law / Metabolic Theory of
// Ecology, Brown et al. 2004), rises in the cold and with movement. Grazers gain energy
// from the plant in their cell; predators from the grazers they catch.
//
// Brains: a 14-10-4 tanh network per animal. The genome (inherited, mutated at birth)
// holds every weight plus a learning-rate gene; the hidden->output layer also has a
// plastic copy that reward-modulated Hebbian learning changes during the animal's life
// (only the genome is inherited, so learning can guide evolution but is not passed on).
//
// alive[i]: 0 free slot, 1 active, 2 died this tick, 3 born this tick.

struct Agent {
  pos: vec2f,       // world xz
  heading: f32,     // radians
  speed: f32,       // world units per tick
  energy: f32,      // 0..1
  age: f32,         // ticks
  kind: u32,        // 0 grazer, 1 predator
  generation: u32,
  lineage: u32,     // founder id, inherited
  lastEnergy: f32,  // energy at the previous tick, for the learning signal
  memory: vec2f,    // recurrent outputs fed back as inputs
}

struct Stats {
  alive: array<atomic<u32>, 2>,
  births: array<atomic<u32>, 2>,
  starved: array<atomic<u32>, 2>,
  old: array<atomic<u32>, 2>,
  eaten: atomic<u32>,
  grazed: atomic<u32>,
  maxGeneration: atomic<u32>,
  _pad: u32,
  generationSum: array<atomic<u32>, 2>,
  energySum: array<atomic<u32>, 2>, // energy * 1000
}

struct FreeHead { count: atomic<i32> }

@group(0) @binding(0) var<uniform> E: Env;
@group(0) @binding(1) var<storage, read> T: TickState;
@group(0) @binding(2) var<uniform> F: FaunaParams;
@group(0) @binding(3) var<storage, read_write> agents: array<Agent>;
@group(0) @binding(4) var<storage, read_write> alive: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> brains: array<f32>;
@group(0) @binding(6) var<storage, read_write> bucketCount: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> bucketStart: array<u32>; // B*B + 1 entries
@group(0) @binding(8) var<storage, read_write> sorted: array<u32>;
@group(0) @binding(9) var<storage, read_write> slotInBucket: array<u32>;
@group(0) @binding(10) var<storage, read_write> freeList: array<u32>;
@group(0) @binding(11) var<storage, read_write> freeHead: FreeHead;
@group(0) @binding(12) var<storage, read_write> stats: Stats;
@group(0) @binding(13) var<storage, read_write> grazing: array<atomic<u32>>;
@group(0) @binding(14) var height: texture_2d<f32>;
@group(0) @binding(15) var water: texture_2d<f32>;
@group(0) @binding(16) var plants: texture_2d<u32>;

const NI = 14u;
const NH = 10u;
const NO = 4u;
const W1 = 0u;                 // NH x NI
const B1 = W1 + NH * NI;       // NH
const W2 = B1 + NH;            // NO x NH
const B2 = W2 + NO * NH;       // NO
const ETA = B2 + NO;           // learning-rate gene
const GENOME = ETA + 1u;       // inherited floats
const PLASTIC = GENOME;        // NO x NH learned copy of W2
const STRIDE = BRAIN_STRIDE;   // floats per slot, from fauna.ts

fn capacity() -> u32 { return arrayLength(&agents); }
fn rnd(i: u32, stream: u32) -> f32 { return rand01(F.seed, vec2u(i, 0x7a11u), T.tick, stream); }

// ---- Spatial grid ------------------------------------------------------------------

fn bucketOf(pos: vec2f) -> u32 {
  let uv = clamp(worldToUv(pos), vec2f(0.0), vec2f(0.99999));
  let b = vec2u(uv * f32(F.buckets));
  return b.y * F.buckets + b.x;
}

@compute @workgroup_size(256)
fn hashClear(@builtin(global_invocation_id) gid: vec3u) {
  let n = F.buckets * F.buckets;
  if (gid.x < n) { atomicStore(&bucketCount[gid.x], 0u); }
  if (gid.x < 2u) {
    atomicStore(&stats.alive[gid.x], 0u);
    atomicStore(&stats.generationSum[gid.x], 0u);
    atomicStore(&stats.energySum[gid.x], 0u);
  }
}

@compute @workgroup_size(256)
fn hashCount(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= capacity() || atomicLoad(&alive[i]) != 1u) { return; }
  let a = agents[i];
  slotInBucket[i] = atomicAdd(&bucketCount[bucketOf(a.pos)], 1u);
  atomicAdd(&stats.alive[a.kind], 1u);
  atomicAdd(&stats.generationSum[a.kind], a.generation);
  atomicAdd(&stats.energySum[a.kind], u32(a.energy * 1000.0));
  atomicMax(&stats.maxGeneration, a.generation);
}

// Exclusive prefix sum over the bucket counts with one workgroup.
var<workgroup> partial: array<u32, 256>;

@compute @workgroup_size(256)
fn hashScan(@builtin(local_invocation_index) t: u32) {
  let n = F.buckets * F.buckets;
  let per = (n + 255u) / 256u;
  let begin = t * per;
  var sum = 0u;
  for (var k = 0u; k < per; k++) {
    if (begin + k < n) { sum += atomicLoad(&bucketCount[begin + k]); }
  }
  partial[t] = sum;
  workgroupBarrier();
  // Hillis-Steele inclusive scan of the 256 partial sums.
  for (var off = 1u; off < 256u; off *= 2u) {
    var v = partial[t];
    if (t >= off) { v += partial[t - off]; }
    workgroupBarrier();
    partial[t] = v;
    workgroupBarrier();
  }
  var running = 0u;
  if (t > 0u) { running = partial[t - 1u]; }
  for (var k = 0u; k < per; k++) {
    if (begin + k < n) {
      bucketStart[begin + k] = running;
      running += atomicLoad(&bucketCount[begin + k]);
    }
  }
  if (t == 255u) { bucketStart[n] = partial[255]; }
}

@compute @workgroup_size(256)
fn hashScatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= capacity() || atomicLoad(&alive[i]) != 1u) { return; }
  sorted[bucketStart[bucketOf(agents[i].pos)] + slotInBucket[i]] = i;
}

// ---- Senses ------------------------------------------------------------------------

fn forageOf(id: u32) -> f32 {
  if (id < 4u) { return F.forageA[id]; }
  return F.forageB[min(id - 4u, 3u)];
}

fn forageAt(pos: vec2f) -> f32 {
  let n = i32(textureDimensions(plants).x);
  let p = clamp(vec2i(worldToUv(pos) * f32(n)), vec2i(0), vec2i(n - 1));
  let cell = textureLoad(plants, p, 0);
  if (cell.r == 0u || (cell.a >> 8u) != 0u) { return 0.0; }
  return forageOf(cell.r - 1u);
}

fn grazersNear(pos: vec2f) -> f32 {
  let b = bucketOf(pos);
  return f32(bucketStart[b + 1u] - bucketStart[b]);
}

struct Nearest { found: bool, dir: vec2f, dist: f32, index: u32, crowd: f32 }

/** Nearest active agent of `kind` within the sense radius, scanning the 3x3 buckets;
    `crowd` counts close agents of the other kind (the caller's own kind). */
fn nearest(me: u32, pos: vec2f, kind: u32) -> Nearest {
  var best = Nearest(false, vec2f(0.0), F.senseRadius, 0u, 0.0);
  let uv = clamp(worldToUv(pos), vec2f(0.0), vec2f(0.99999));
  let c = vec2i(uv * f32(F.buckets));
  let nb = i32(F.buckets);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let q = c + vec2i(dx, dy);
      if (any(q < vec2i(0)) || any(q >= vec2i(nb))) { continue; }
      let b = u32(q.y * nb + q.x);
      let end = min(bucketStart[b + 1u], bucketStart[b] + 48u); // cap work in crowds
      for (var s = bucketStart[b]; s < end; s++) {
        let j = sorted[s];
        if (j == me) { continue; }
        let o = agents[j];
        let d = o.pos - pos;
        let dist = length(d);
        if (o.kind == kind) {
          if (dist < best.dist) { best.found = true; best.dir = d / max(dist, 1e-4); best.dist = dist; best.index = j; }
        } else if (dist < 1.5) {
          best.crowd += 1.0;
        }
      }
    }
  }
  return best;
}

fn depthAt(pos: vec2f) -> f32 { return sampleField(water, worldToUv(pos)); }
fn groundAt(pos: vec2f) -> f32 { return sampleField(height, worldToUv(pos)); }
fn wet(pos: vec2f) -> bool { return groundAt(pos) < E.seaLevel + 0.004 || depthAt(pos) > F.maxWade; }

// ---- Brain ---------------------------------------------------------------------------

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

// ---- Update --------------------------------------------------------------------------

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= capacity() || atomicLoad(&alive[i]) != 1u) { return; }
  var a = agents[i];
  let base = i * STRIDE;
  let fwd = vec2f(cos(a.heading), sin(a.heading));
  let left = vec2f(cos(a.heading - 0.6), sin(a.heading - 0.6));
  let right = vec2f(cos(a.heading + 0.6), sin(a.heading + 0.6));
  let reach = F.senseRadius * 0.4;

  // Inputs.
  var x: array<f32, 14>;
  x[0] = 1.0;
  if (a.kind == 0u) {
    x[1] = forageAt(a.pos + left * reach);
    x[2] = forageAt(a.pos + fwd * reach);
    x[3] = forageAt(a.pos + right * reach);
  } else {
    x[1] = min(grazersNear(a.pos + left * reach * 2.0) / 4.0, 1.0);
    x[2] = min(grazersNear(a.pos + fwd * reach * 2.0) / 4.0, 1.0);
    x[3] = min(grazersNear(a.pos + right * reach * 2.0) / 4.0, 1.0);
  }
  let other = nearest(i, a.pos, 1u - a.kind);
  let closeness = select(0.0, 1.0 - other.dist / F.senseRadius, other.found);
  let side = fwd.x * other.dir.y - fwd.y * other.dir.x; // + when the other is on the +heading side
  x[4] = side * closeness;
  x[5] = dot(fwd, other.dir) * closeness;
  x[6] = closeness;
  x[7] = a.energy;
  let h0 = groundAt(a.pos);
  x[8] = clamp((groundAt(a.pos + fwd * reach) - h0) * E.heightScale, -1.0, 1.0);
  x[9] = select(0.0, 1.0, wet(a.pos + fwd * reach));
  let season = seasonAt(T.tick);
  let tempC = airTempAt(season) - LAPSE * h0;
  x[10] = clamp(tempC / 20.0, -1.0, 1.0);
  x[11] = min(other.crowd / 4.0, 1.0);
  x[12] = a.memory.x;
  x[13] = a.memory.y;

  // Forward pass.
  var hid: array<f32, 10>;
  for (var j = 0u; j < NH; j++) {
    var s = brains[base + B1 + j];
    for (var k = 0u; k < NI; k++) { s += brains[base + W1 + j * NI + k] * x[k]; }
    hid[j] = tanh(s);
  }
  var out: array<f32, 4>;
  for (var o = 0u; o < NO; o++) {
    var s = brains[base + B2 + o];
    for (var j = 0u; j < NH; j++) { s += brains[base + PLASTIC + o * NH + j] * hid[j]; }
    out[o] = tanh(s);
  }

  // Lifetime learning: reward-modulated Hebbian change on the plastic output layer.
  if (F.learning != 0u) {
    let reward = clamp((a.energy - a.lastEnergy) * F.rewardScale, -1.0, 1.0);
    let eta = F.learnRate * sigmoid(brains[base + ETA]);
    if (abs(reward) > 1e-4) {
      for (var o = 0u; o < NO; o++) {
        for (var j = 0u; j < NH; j++) {
          let w = base + PLASTIC + o * NH + j;
          brains[w] = clamp(brains[w] + eta * reward * hid[j] * out[o], -4.0, 4.0);
        }
      }
    }
  }
  a.lastEnergy = a.energy;
  a.memory = vec2f(out[2], out[3]);

  // Move.
  let maxStep = F.maxStep[a.kind];
  a.heading += out[0] * F.maxTurn;
  var speed = maxStep * (0.5 + 0.5 * out[1]);
  let dir = vec2f(cos(a.heading), sin(a.heading));
  var next = a.pos + dir * speed;
  let half = E.worldSize * 0.5 - 0.5;
  next = clamp(next, vec2f(-half), vec2f(half));
  let climb = max(groundAt(next) - h0, 0.0) * E.heightScale;
  if (wet(next) || climb > F.maxClimb * speed) {
    next = a.pos;
    speed = 0.0;
    a.heading += 1.2 * (rnd(i, 1u) - 0.5) + 1.57;
  }
  a.pos = next;
  a.speed = speed;

  // Metabolism: basal cost ~ mass^0.75, more in the cold, plus the cost of moving.
  let cold = 1.0 + F.coldCost * clamp((5.0 - tempC) / 15.0, 0.0, 2.0);
  let effort = speed / maxStep;
  a.energy -= F.basal[a.kind] * cold + F.moveCost[a.kind] * effort * effort * (1.0 + climb);
  a.age += 1.0;

  // Eat.
  if (a.kind == 0u && a.energy < 0.95) {
    let f = forageAt(a.pos);
    if (f > 0.0) {
      let n = i32(textureDimensions(plants).x);
      let p = clamp(vec2i(worldToUv(a.pos) * f32(n)), vec2i(0), vec2i(n - 1));
      if (atomicExchange(&grazing[u32(p.y * n + p.x)], 1u) == 0u) {
        a.energy = min(1.0, a.energy + f * F.plantGain);
        atomicAdd(&stats.grazed, 1u);
      }
    }
  } else if (a.kind == 1u && other.found && other.dist < F.attackRadius && a.energy < 0.9 && rnd(i, 4u) < F.huntSuccess) {
    let r = atomicCompareExchangeWeak(&alive[other.index], 1u, 2u);
    if (r.exchanged) {
      a.energy = min(1.0, a.energy + F.preyGain);
      atomicAdd(&stats.eaten, 1u);
    }
  }

  // Die.
  let maxAge = F.maxAge[a.kind] * (0.8 + 0.4 * rnd(i, 2u));
  if (a.energy <= 0.0 || a.age > maxAge) {
    let r = atomicCompareExchangeWeak(&alive[i], 1u, 2u);
    if (r.exchanged) {
      if (a.energy <= 0.0) { atomicAdd(&stats.starved[a.kind], 1u); }
      else { atomicAdd(&stats.old[a.kind], 1u); }
    }
  }
  agents[i] = a;
}

// Dead slots go back on the free list; last tick's newborns become active.
@compute @workgroup_size(256)
fn settle(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= capacity()) { return; }
  let s = atomicLoad(&alive[i]);
  if (s == 2u) {
    atomicStore(&alive[i], 0u);
    let k = atomicAdd(&freeHead.count, 1);
    freeList[u32(k)] = i;
  } else if (s == 3u) {
    atomicStore(&alive[i], 1u);
  }
}

fn gaussian(i: u32, stream: u32) -> f32 {
  let u1 = max(rnd(i, stream), 1e-7);
  let u2 = rnd(i, stream + 1u);
  return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

@compute @workgroup_size(64)
fn breed(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= capacity() || atomicLoad(&alive[i]) != 1u) { return; }
  var a = agents[i];
  if (a.energy < F.breedEnergy || a.age < F.matureAge[a.kind]) { return; }
  // Population ceiling per kind keeps a runaway boom from taking every slot.
  if (f32(atomicLoad(&stats.alive[a.kind])) >= F.maxPopulation[a.kind]) { return; }

  let k = atomicSub(&freeHead.count, 1) - 1;
  if (k < 0) { atomicAdd(&freeHead.count, 1); return; }
  let c = freeList[u32(k)];

  // Parent and child split the energy left after the cost of breeding.
  let share = (a.energy - F.breedCost) * 0.5;
  a.energy = share;
  agents[i] = a;

  var child = a;
  child.energy = share;
  child.lastEnergy = share;
  child.age = 0.0;
  child.generation = a.generation + 1u;
  child.memory = vec2f(0.0);
  child.heading = a.heading + 3.14159 * (rnd(i, 3u) - 0.5);
  child.pos = a.pos - vec2f(cos(child.heading), sin(child.heading)) * 0.4;
  agents[c] = child;

  // Genome: copy with Gaussian mutations. The plastic layer starts from the genome.
  let pb = i * STRIDE;
  let cb = c * STRIDE;
  for (var w = 0u; w < GENOME; w++) {
    var g = brains[pb + w];
    if (rnd(i, 10u + w * 3u) < F.mutationRate) { g += F.mutationSize * gaussian(i, 11u + w * 3u); }
    brains[cb + w] = clamp(g, -6.0, 6.0);
  }
  for (var w = 0u; w < NO * NH; w++) { brains[cb + PLASTIC + w] = brains[cb + W2 + w]; }

  atomicStore(&alive[c], 3u);
  atomicAdd(&stats.births[a.kind], 1u);
  atomicMax(&stats.maxGeneration, child.generation);
}

// ---- Founders: the initial population, and immigrants when a kind dies out ----------

fn founderRand(i: u32, stream: u32) -> f32 { return rand01(F.seed, vec2u(i, 0x5eedu), T.tick, stream); }

fn found(i: u32, kind: u32) {
  // A random spot on dry land.
  var pos = vec2f(0.0);
  for (var tries = 0u; tries < 16u; tries++) {
    pos = (vec2f(founderRand(i, tries * 2u), founderRand(i, tries * 2u + 1u)) - 0.5) * E.worldSize * 0.9;
    if (!wet(pos) && groundAt(pos) < 0.6) { break; }
  }

  var a: Agent;
  a.pos = pos;
  a.heading = founderRand(i, 40u) * 6.2831853;
  a.speed = 0.0;
  a.energy = 0.5 + 0.3 * founderRand(i, 41u);
  a.lastEnergy = a.energy;
  a.age = founderRand(i, 42u) * F.matureAge[kind] * 2.0;
  a.kind = kind;
  a.generation = 0u;
  a.lineage = i ^ (T.tick << 16u);
  a.memory = vec2f(0.0);
  agents[i] = a;

  // Small random weights plus an instinct: grazers steer up the food gradient and away
  // from predators, predators steer toward grazers. Evolution refines (or discards) it.
  let b = i * STRIDE;
  for (var w = 0u; w < GENOME; w++) { brains[b + w] = (founderRand(i, 100u + w) - 0.5) * 0.6; }
  brains[b + W1 + 0u * NI + 4u] = 2.5;               // hidden 0 <- side of the other animal
  brains[b + W1 + 1u * NI + 3u] = 2.5;               // hidden 1 <- food on the right
  brains[b + W1 + 1u * NI + 1u] = -2.5;              //          - food on the left
  brains[b + W1 + 2u * NI + 6u] = 2.5;               // hidden 2 <- closeness of the other
  let toward = select(-1.0, 1.0, kind == 1u);
  brains[b + W2 + 0u * NH + 0u] = 1.5 * toward;      // turn toward prey / away from predators
  brains[b + W2 + 0u * NH + 1u] = 1.2;               // turn toward food
  brains[b + W2 + 1u * NH + 2u] = 1.5;               // speed up when another animal is close
  brains[b + B2 + 1u] = 0.2;                         // cruise
  brains[b + ETA] = 0.0;
  for (var w = 0u; w < NO * NH; w++) { brains[b + PLASTIC + w] = brains[b + W2 + w]; }
}

@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let cap = capacity();
  if (i >= cap) { return; }
  let total = min(F.initialGrazers + F.initialPredators, cap);
  if (i >= total) {
    atomicStore(&alive[i], 0u);
    freeList[i - total] = i;
    return;
  }
  found(i, select(0u, 1u, i >= F.initialGrazers));
  atomicStore(&alive[i], 1u);
}

/** Adds F.immigrants founders (grazers, predators) in free slots. */
@compute @workgroup_size(64)
fn immigrate(@builtin(global_invocation_id) gid: vec3u) {
  let g = u32(F.immigrants.x);
  let p = u32(F.immigrants.y);
  if (gid.x >= g + p) { return; }
  let k = atomicSub(&freeHead.count, 1) - 1;
  if (k < 0) { atomicAdd(&freeHead.count, 1); return; }
  let i = freeList[u32(k)];
  found(i, select(0u, 1u, gid.x >= g));
  atomicStore(&alive[i], 3u); // active from the next settle
}
