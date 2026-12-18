# biome-sim

A GPU ecosystem simulator in the browser, built on WebGPU compute. Seasons and weather
drive water and erosion across an island, plants compete for niches, and grazers and
predators with evolving, learning neural brains live off them. Everything is simulated
and drawn on the GPU.

## Run

```
npm install
npm run dev      # http://localhost:5173
npm test         # unit tests
npm run build    # typecheck + production build
```

Needs a browser with WebGPU (Chrome / Edge 113+, Safari 26, Firefox 141+ on Windows).

URL options override the world config, for example `?grid=1024&seed=7`:

| key | default | meaning |
|---|---|---|
| `grid` | 512 | cells per side (multiple of 8, 64..4096) |
| `seed` | 1 | seed for terrain and every random process |
| `worldSize` | 100 | world width in units |
| `heightScale` | 18 | world height of a normalized height of 1 |
| `seaLevel` | 0.05 | normalized sea height at the map edge |
| `ticksPerSecond` | 120 | simulation ticks per real second at speed 1 |
| `maxTicksPerFrame` | 16 | cap on ticks per frame |

## Design

- **Fixed-step time.** The simulation advances in whole ticks, never by frame time,
  so a run gives the same result at any frame rate or headless (`src/core/clock.ts`).
- **No global GPU state.** Every module receives a `GpuContext` and a `WorldConfig`, and
  never touches the DOM or the URL, so the same code can run against a headless device
  (`src/core/gpu.ts`, `src/sim/module.ts`).
- **One definition per uniform struct.** A struct's field list generates both the WGSL
  declaration and the packing code (`src/core/params.ts`); a test checks every field the
  shader reads is declared.
- **Counter-based randomness.** Noise and random numbers come from integer hashes of
  (seed, cell, tick), not `sin()`, so a seed gives the same world on any GPU vendor.
- **Modules couple through shared fields** (`src/sim/fields.ts`), each with one writer.
  Every tick runs weather, erosion, vegetation, then fauna in one compute pass. Season and
  cloud motion are computed on the GPU from the tick counter, so a batch of ticks needs
  no CPU work between ticks.

## Modules

### Climate (`src/sim/climate.ts`, `src/shaders/env.wgsl`)

Four seasons with their own length, air temperature, sun elevation and colors, blended
smoothly. Temperature falls with altitude (lapse rate) and rises on sun-facing slopes.
Wind drives drifting fBm cloud cover.

### Weather (`src/sim/weather`)

Rain is concentrated under clouds, with total rainfall kept constant whatever the cover.
Below freezing it falls as snow. The snow pack accumulates and melts back into the water
(after Cordonnier et al. 2018).

### Erosion (`src/sim/erosion`)

Hydraulic erosion with the virtual-pipe shallow-water model (O'Brien & Hodgins 1995;
Mei, Decaudin & Hu 2007), capacity-based sediment pickup and deposition, sediment
advected with the water flux so soil + sediment is conserved, thermal erosion by talus
slippage (Musgrave et al. 1989; Jako & Toth 2011) and linear soil creep. Plant roots
hold soil in place. The map edge is open sea.

### Vegetation (`src/sim/vegetation`)

A cellular automaton with one plant per cell and up to eight species. Each species has a
niche over height, moisture, slope and temperature, and the weakest factor limits it
(after Cordonnier et al. 2017). Plants spread seed downwind, compete for water and room,
go dormant in the cold, bloom, wilt and die. A census counts every event per species.

### Fauna (`src/sim/fauna`)

Up to 32k animals in GPU buffers.

- **Neighbors.** Each tick builds a spatial grid by counting sort (count, prefix-scan,
  scatter), so animals can find their neighbors.
- **Energy.** Metabolism scales with body mass^0.75 (Kleiber's law), costs more in the
  cold and when moving fast. Grazers eat the plant in their cell. Predators strike
  grazers in range, with a set chance of success. Atomics make sure every plant and every
  prey is eaten only once.
- **Brains.** Each animal has a 14-10-4 recurrent network. Its inputs are food, the
  nearest other animal, energy, slope, water, temperature and two memory units. Its
  outputs are turn, speed and the two memory units. The genome holds every weight plus a
  learning-rate gene, and is copied with Gaussian mutation at birth.
- **Learning.** During life, reward-modulated Hebbian learning (reward = change in
  energy) adapts a plastic copy of the output layer. Only the genome is inherited, so
  learning can guide evolution (the Baldwin effect) without being passed on.
- **Population.** Births reuse dead slots through a GPU free list. A small immigration
  floor (as in Polyworld) brings in new founders when a kind dies out. Over a run the
  populations go through predator-prey cycles, driven by the seasons.

## Rendering

- **Terrain** (`src/render/terrain.*`). The mesh comes straight from the height texture,
  with no vertex buffers. Shading uses X-Toon tone textures (Barla et al. 2006) with one
  layer per season, and detail drops with distance. It also has soft sun shadows marched
  over the heightfield, two-scale ambient occlusion and cloud shadows. Water has depth
  absorption, Fresnel sky reflection and a sun glint. There are ten debug views (height,
  moisture, slope, temperature, snow, water, rain map, species, viability, root cover).
- **Flowers** (`src/render/flowers.*`). A compute pass culls plant cells against the view
  frustum. It sorts each visible flower into a near or far detail level by its size on
  screen, and draws both levels with `drawIndirect`. Each flower mesh (stem, leaves,
  petals that open and wilt, center) is built procedurally from the vertex index and
  sways in the wind.
- **Sky, clouds, rain and snow** (`src/render/atmosphere.*`). A gradient sky with a sun,
  stacked translucent cloud layers, and particles that only fall under clouds.
- **Animals** (`src/render/fauna.*`). Drawn straight from the agent buffer, colored by
  kind, lineage, energy or generation.

## Interface

- The pipeline panel shows each stage of a tick (season, weather, erosion, ecosystem,
  fauna). Each stage and each coupling between stages can be switched off.
- The census charts plant species and animal populations over time.
- Every parameter has a control in lil-gui folders.
- Walk mode (WASD, drag to look, shift to run, Esc to leave) puts you on the ground.

## Roadmap

1. Headless runner (Dawn / wgpu) with golden-hash determinism tests.
2. Continuous vegetation biomass with water-vegetation feedback (Rietkerk et al. 2004).
3. Larger brains and a Python bridge for offline training and analysis.
4. Validation against ecological datasets and patterns.

## Origin

Grew out of `webgpu-biome-sim`, a CIS 5650 (UPenn, Fall 2026) group project by
Anna Dai, Lilian Xiao and Ximing Luo. This repository is a ground-up rewrite with a new
architecture.
