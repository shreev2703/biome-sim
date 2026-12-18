// Integer-hash noise. Lattice values come from an integer hash, not sin(), so a seed
// produces the same terrain on every GPU vendor (sin() precision varies by driver).

// PCG-style 3D hash (Jarzynski & Olano, "Hash Functions for GPU Rendering", JCGT 2020).
fn pcg3d(vIn: vec3u) -> vec3u {
  var v = vIn * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  return v;
}

// Uniform in [0, 1) for an integer lattice point and seed.
fn latticeValue(i: vec2i, seed: u32) -> f32 {
  return f32(pcg3d(vec3u(bitcast<vec2u>(i), seed)).x >> 8u) * (1.0 / 16777216.0);
}

// Counter-based random numbers: the same (seed, cell, tick, stream) always gives the
// same value, independent of thread scheduling. Use a distinct stream per use site.
fn rand01(seed: u32, cell: vec2u, tick: u32, stream: u32) -> f32 {
  let h = pcg3d(vec3u(cell.x ^ (stream * 0x9E3779B9u), cell.y ^ seed, tick));
  return f32(h.x >> 8u) * (1.0 / 16777216.0);
}

fn valueNoise(p: vec2f, seed: u32) -> f32 {
  let i = vec2i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); // quintic fade, C2-continuous
  let a = latticeValue(i, seed);
  let b = latticeValue(i + vec2i(1, 0), seed);
  let c = latticeValue(i + vec2i(0, 1), seed);
  let d = latticeValue(i + vec2i(1, 1), seed);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Fractional Brownian motion, 6 octaves, rotated between octaves to hide the lattice.
fn fbm(pIn: vec2f, seed: u32) -> f32 {
  var p = pIn;
  var sum = 0.0;
  var amp = 0.5;
  let rot = mat2x2f(0.8, 0.6, -0.6, 0.8);
  for (var o = 0u; o < 6u; o++) {
    sum += amp * valueNoise(p, seed + o);
    p = rot * p * 2.0;
    amp *= 0.5;
  }
  return sum / 0.984375; // normalize: sum of amplitudes 0.5 + ... + 1/64
}

// Ridged multifractal (Musgrave): sharp crests where the noise crosses its midpoint,
// each octave weighted by the one above so detail gathers on the ridges.
fn ridged(pIn: vec2f, seed: u32) -> f32 {
  var p = pIn;
  var sum = 0.0;
  var amp = 0.5;
  var weight = 1.0;
  let rot = mat2x2f(0.8, 0.6, -0.6, 0.8);
  for (var o = 0u; o < 6u; o++) {
    var r = 1.0 - abs(2.0 * valueNoise(p, seed + 101u + o) - 1.0);
    r = r * r * weight;
    weight = clamp(r * 2.0, 0.0, 1.0);
    sum += amp * r;
    p = rot * p * 2.0;
    amp *= 0.5;
  }
  return sum / 0.984375;
}
