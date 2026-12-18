import GUI, { type Controller } from 'lil-gui';
import { FixedStepClock } from './core/clock';
import { parseConfig } from './core/config';
import { attachCanvas, createGpu, Readback } from './core/gpu';
import { Climate } from './sim/climate';
import { DEFAULT_EROSION, ErosionModule } from './sim/erosion/erosion';
import { DEFAULT_FAUNA, FaunaModule } from './sim/fauna/fauna';
import { Fields } from './sim/fields';
import { World } from './sim/module';
import { SEASON_NAMES } from './sim/season_math';
import { MAX_SPECIES, VegetationModule } from './sim/vegetation/vegetation';
import { WeatherModule } from './sim/weather/weather';
import { Atmosphere } from './render/atmosphere';
import { OrbitCamera, WalkCamera, type ViewCamera } from './render/camera';
import { COLOR_BY, FaunaRenderer } from './render/fauna';
import { FlowerRenderer } from './render/flowers';
import { Frame } from './render/frame';
import { Look, VIEWS } from './render/look';
import { TerrainRenderer } from './render/terrain';
import { Census } from './ui/census';
import { StagesPanel } from './ui/stages';

function fail(message: string) {
  const el = document.getElementById('error')!;
  el.textContent = message;
  el.style.display = 'grid';
}

const toHex = (c: number[]) => '#' + c.map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, '0')).join('');
const fromHex = (hex: string, into: number[]) => {
  for (let i = 0; i < 3; i++) into[i] = parseInt(hex.slice(1 + i * 2, 3 + i * 2), 16) / 255;
};

async function main() {
  const config = parseConfig(location.search);
  const canvas = document.getElementById('view') as HTMLCanvasElement;
  const hud = document.getElementById('hud')!;
  const side = document.getElementById('side')!;
  const walkHint = document.getElementById('walkhint')!;

  const gpu = await createGpu({ onLost: (info) => fail(`GPU device lost: ${info.message}`) });
  const { context, format } = attachCanvas(gpu, canvas);

  // --- Simulation: modules run in this order every tick ---
  const fields = new Fields(gpu, config);
  const climate = new Climate(gpu, config);
  const world = new World(gpu, config);
  const weather = world.add(new WeatherModule(gpu, config, fields, climate, world.tickBuffer));
  const erosion = world.add(new ErosionModule(gpu, config, fields));
  const vegetation = world.add(new VegetationModule(gpu, config, fields, climate, world.tickBuffer));
  const fauna = world.add(new FaunaModule(gpu, config, fields, climate, world.tickBuffer, vegetation));
  const clock = new FixedStepClock(config);

  // --- Rendering ---
  const look = new Look(gpu);
  const frame = new Frame(gpu, format, climate.uniform);
  const terrain = new TerrainRenderer(gpu, frame.ctx, fields, vegetation, look);
  const flowers = new FlowerRenderer(gpu, frame.ctx, fields, vegetation, look);
  const animals = new FaunaRenderer(gpu, frame.ctx, fields, fauna, look);
  const atmosphere = new Atmosphere(gpu, frame.ctx, fields, climate);

  // A CPU copy of the height field, for walking on the ground.
  const n = config.grid;
  const heights = new Float32Array(n * n);
  const heightReadback = new Readback(gpu, n * n * 4, 'heights');
  let heightsDue = 0;
  const heightAt = (x: number, z: number) => {
    const u = Math.min(n - 1, Math.max(0, Math.floor((x / config.worldSize + 0.5) * n)));
    const v = Math.min(n - 1, Math.max(0, Math.floor((z / config.worldSize + 0.5) * n)));
    return Math.max(heights[v * n + u], config.seaLevel) * config.heightScale;
  };

  const orbit = new OrbitCamera(config.worldSize);
  const walk = new WalkCamera(config.worldSize, heightAt);
  orbit.attach(canvas);
  walk.attach(canvas);
  let camera: ViewCamera = orbit;
  const view = { walking: false };
  const setWalking = (on: boolean) => {
    view.walking = on;
    orbit.active = !on;
    walk.active = on;
    walkHint.style.display = on ? 'block' : 'none';
    if (on) walk.placeAt(orbit.target[0], orbit.target[2], orbit.yaw + Math.PI);
    camera = on ? walk : orbit;
  };
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && view.walking) { setWalking(false); gui.controllersRecursive().forEach((c) => c.updateDisplay()); } });

  const census = new Census(gpu, vegetation, fauna, () => vegetation.species.map((s) => s.name));

  const reset = () => {
    fields.clear();
    climate.reset();
    climate.upload(0, 0, erosion.stepDt, erosion.settings.rainRate, 0);
    vegetation.uploadSpecies();
    const encoder = gpu.device.createCommandEncoder();
    world.reset(encoder);
    gpu.device.queue.submit([encoder.finish()]);
    clock.reset();
    census.clear();
    heightsDue = 0;
  };
  reset();

  const respawnAnimals = () => {
    const encoder = gpu.device.createCommandEncoder();
    fauna.reset(encoder);
    gpu.device.queue.submit([encoder.finish()]);
    census.clear();
  };

  // --- Pipeline panel ---
  const stages = new StagesPanel([
    {
      name: 'Season',
      detail: () => `${climate.now}, ${climate.airTemp.toFixed(1)} °C at sea level`,
      get: () => climate.cycling,
      set: (on) => climate.setCycling(on, clock.tick),
    },
    {
      name: 'Weather',
      detail: () => `wind ${climate.wind.strength.toFixed(1)} · cover ${(climate.clouds.cover * 100).toFixed(0)}% · ${climate.airTemp < 1 ? 'snow' : 'rain'}`,
      get: () => weather.enabled,
      set: (on) => (weather.enabled = on),
      couplings: [
        { name: 'clouds steer the rain', get: () => climate.clouds.rainUnderClouds, set: (on) => (climate.clouds.rainUnderClouds = on) },
        { name: 'snow pack and melt', get: () => weather.settings.snow, set: (on) => (weather.settings.snow = on) },
      ],
    },
    {
      name: 'Erosion',
      detail: () => `${erosion.eroding ? 'water and sediment' : 'water only'} · dt ${erosion.stepDt.toFixed(3)} s`,
      get: () => erosion.eroding,
      set: (on) => (erosion.eroding = on),
      couplings: [{ name: 'roots hold the soil', get: () => erosion.settings.rootHold > 0, set: (on) => (erosion.settings.rootHold = on ? DEFAULT_EROSION.rootHold : 0) }],
    },
    {
      name: 'Ecosystem',
      detail: () => `${vegetation.settings.speciesCount} species · ${census.plants.reduce((a, b) => a + b, 0).toLocaleString()} plants`,
      get: () => vegetation.enabled,
      set: (on) => (vegetation.enabled = on),
    },
    {
      name: 'Fauna',
      detail: () => {
        const f = census.fauna;
        return f ? `${f.alive[0].toLocaleString()} grazers · ${f.alive[1].toLocaleString()} predators · gen ${f.maxGeneration}` : '';
      },
      get: () => fauna.enabled,
      set: (on) => (fauna.enabled = on),
      couplings: [{ name: 'lifetime learning', get: () => fauna.settings.learning, set: (on) => (fauna.settings.learning = on) }],
    },
  ]);
  side.append(stages.element, census.element);

  // --- Controls ---
  const gui = new GUI({ title: 'biome-sim' });
  const refresh = () => gui.controllersRecursive().forEach((c: Controller) => c.updateDisplay());
  const run = { paused: false, speed: 1 };
  gui.add(run, 'paused').onChange((p: boolean) => (clock.speed = p ? 0 : run.speed));
  gui.add(run, 'speed', 0.25, 8, 0.25).onChange((s: number) => { if (!run.paused) clock.speed = s; });
  gui.add({ reset }, 'reset').name('regenerate');
  gui.add({ next: () => { config.seed += 1; reset(); refresh(); } }, 'next').name('new world (next seed)');
  gui.add(config, 'seed').name('seed').disable().listen();
  gui.add(view, 'walking').name('walk mode').onChange(setWalking).listen();

  const seasons = gui.addFolder('Seasons');
  const seasonCtl = { season: climate.season };
  seasons.add(seasonCtl, 'season', 0, 0.999, 0.001).name('season (0 spring)').listen().onChange((v: number) => climate.setSeason(v, clock.tick));
  seasons.add(climate, 'cycling').name('cycle').onChange((on: boolean) => climate.setCycling(on, clock.tick));
  for (const s of [0, 1, 2, 3]) {
    const f = seasons.addFolder(SEASON_NAMES[s]).close();
    const l = climate.looks[s];
    f.add(l, 'seconds', 1, 120, 1).name('length (s)');
    f.add(l, 'airTemp', -20, 35, 0.5).name('air temp (°C)');
    f.add(l, 'sunElevation', 5, 85, 1).name('sun elevation');
    for (const key of ['grass', 'dryGrass', 'sky', 'light'] as const) {
      const proxy = { c: toHex(l[key]) };
      f.addColor(proxy, 'c').name(key).onChange((hex: string) => fromHex(hex, l[key]));
    }
  }
  seasons.close();

  const weatherFolder = gui.addFolder('Weather').close();
  weatherFolder.add(climate.wind, 'direction', 0, 360, 1).name('wind direction');
  weatherFolder.add(climate.wind, 'strength', 0, 4, 0.05).name('wind strength');
  weatherFolder.add(climate.clouds, 'show').name('clouds');
  weatherFolder.add(climate.clouds, 'cover', 0, 1, 0.01);
  weatherFolder.add(climate.clouds, 'alpha', 0, 1, 0.01).name('opacity');
  weatherFolder.add(climate.clouds, 'scale', 0.01, 0.15, 0.001).name('cloud scale');
  weatherFolder.add(climate.clouds, 'layers', 1, 6, 1);
  weatherFolder.add(climate.clouds, 'rainUnderClouds').name('rain under clouds');
  weatherFolder.add(atmosphere, 'showPrecipitation').name('draw rain / snow');
  weatherFolder.add(weather.settings, 'snow').name('snow pack');
  weatherFolder.add(weather.settings, 'melt', 0, 0.002, 0.00001).name('melt rate');

  const s = erosion.settings;
  const water = gui.addFolder('Water').close();
  water.add(s, 'rainRate', 0, 0.005).name('rain rate');
  water.add(s, 'evaporation', 0, 0.2).name('evaporation (Ke)');
  water.add(s, 'pipeCoeff', 0.1, 20).name('flow speed');
  const hydraulic = gui.addFolder('Hydraulic erosion').close();
  hydraulic.add(erosion, 'eroding').name('erosion on');
  hydraulic.add(s, 'capacity', 0, 0.005).name('capacity (Kc)');
  hydraulic.add(s, 'pickup', 0, 1).name('pick-up (Ks)');
  hydraulic.add(s, 'deposit', 0, 1).name('deposit (Kd)');
  hydraulic.add(s, 'minSlope', 0.01, 0.1).name('min slope');
  hydraulic.add(s, 'fullDepth', 0.001, 0.05).name('full-strength depth');
  hydraulic.add(s, 'rootHold', 0, 1).name('root hold');
  const thermal = gui.addFolder('Thermal erosion').close();
  thermal.add(s, 'slideRate', 0, 1).name('slide rate (Kt)');
  thermal.add(s, 'talus', 0.001, 0.05).name('talus');
  thermal.add(s, 'creep', 0, 0.02).name('soil creep');
  thermal.add({ defaults: () => { Object.assign(s, DEFAULT_EROSION); refresh(); } }, 'defaults').name('reset erosion parameters');

  const plants = gui.addFolder('Plants').close();
  const vs = vegetation.settings;
  plants.add(vs, 'speciesCount', 1, MAX_SPECIES, 1).name('species');
  plants.add(vs, 'spawnRate', 0, 1, 0.01).name('spawn rate');
  plants.add(vs, 'mortality', 0, 0.3, 0.005);
  plants.add(vs, 'lifespan', 10, 400, 1).name('lifespan (steps)');
  plants.add(vs, 'dieBack', -10, 10, 0.5).name('cold shift (°C)');
  plants.add(vs, 'sprout', 0, 8, 0.5).name('sprout warmth (°C)');
  plants.add(vs, 'stepsPerSecond', 1, 30, 1).name('steps per second');
  vegetation.species.forEach((sp, i) => {
    const f = plants.addFolder(sp.name).close();
    const up = () => vegetation.uploadSpecies();
    f.add(sp.height, '0', 0, 1, 0.01).name('height min').onChange(up);
    f.add(sp.height, '1', 0, 1, 0.01).name('height max').onChange(up);
    f.add(sp.moisture, '0', 0, 1, 0.01).name('moisture min').onChange(up);
    f.add(sp.moisture, '1', 0, 1, 0.01).name('moisture max').onChange(up);
    f.add(sp, 'slopeMax', 0, 1, 0.01).name('max slope').onChange(up);
    f.add(sp, 'cold', -20, 20, 0.5).name('cold limit (°C)').onChange(up);
    f.add(sp, 'hardy', 0, 1, 0.01).name('frost hardy').onChange(up);
    f.add(sp, 'crowd', 0, 8, 1).name('crowd tolerance').onChange(up);
    f.add(sp, 'forage', 0, 3, 0.05).name('food value').onChange(up);
    const shape = flowers.shapes[i];
    const sh = () => flowers.uploadShapes();
    f.add(shape, 'scale', 0.1, 1.5, 0.01).name('flower size').onChange(sh);
    f.add(shape, 'stemHeight', 0.2, 2, 0.01).name('stem height').onChange(sh);
    f.add(shape, 'petalCount', 3, 10, 1).name('petals').onChange(sh);
    f.add(shape, 'petalLength', 0.05, 0.5, 0.01).name('petal length').onChange(sh);
    f.add(shape, 'petalCup', 0, 1, 0.01).name('petal cup').onChange(sh);
    const pc = { c: toHex(shape.petalColor) };
    f.addColor(pc, 'c').name('petal color').onChange((hex: string) => { fromHex(hex, shape.petalColor); sh(); });
  });

  const flowersFolder = gui.addFolder('Flower rendering').close();
  flowersFolder.add(look, 'showPlants').name('draw flowers');
  flowersFolder.add(look, 'culling').name('frustum culling');
  flowersFolder.add(look, 'freezeCulling').name('freeze culling');
  flowersFolder.add(look, 'detailLevels').name('detail levels');
  flowersFolder.add(look, 'farPixels', 4, 128, 1).name('far below (px)');
  flowersFolder.add(look, 'tintFar').name('tint far level');

  const animalsFolder = gui.addFolder('Animals').close();
  const fs = fauna.settings;
  animalsFolder.add(look, 'showFauna').name('draw animals');
  animalsFolder.add(animals, 'colorBy', COLOR_BY as unknown as string[]).name('color by');
  animalsFolder.add(animals, 'scale', 0.3, 3, 0.05).name('draw size');
  animalsFolder.add({ respawnAnimals }, 'respawnAnimals').name('respawn animals');
  animalsFolder.add(fs, 'initialGrazers', 0, 20000, 10).name('start grazers');
  animalsFolder.add(fs, 'initialPredators', 0, 3000, 5).name('start predators');
  const body = animalsFolder.addFolder('Bodies and energy').close();
  body.add(fs, 'grazerSpeed', 0.5, 10, 0.1).name('grazer speed');
  body.add(fs, 'predatorSpeed', 0.5, 12, 0.1).name('predator speed');
  body.add(fs, 'grazerMass', 0.2, 5, 0.05).name('grazer mass');
  body.add(fs, 'predatorMass', 0.2, 8, 0.05).name('predator mass');
  body.add(fs, 'metabolism', 0, 0.2, 0.001).name('basal metabolism');
  body.add(fs, 'moveCost', 0, 0.2, 0.001).name('cost of moving');
  body.add(fs, 'coldCost', 0, 3, 0.05).name('cost of cold');
  body.add(fs, 'plantGain', 0, 0.3, 0.005).name('energy per plant');
  body.add(fs, 'preyGain', 0, 1, 0.01).name('energy per prey');
  body.add(fs, 'grazerLifespan', 5, 300, 1).name('grazer lifespan (s)');
  body.add(fs, 'predatorLifespan', 5, 300, 1).name('predator lifespan (s)');
  body.add(fs, 'maturity', 1, 60, 0.5).name('maturity (s)');
  body.add(fs, 'breedEnergy', 0.3, 1, 0.01).name('breeding energy');
  body.add(fs, 'senseRadius', 0.5, 3, 0.05).name('sense radius');
  body.add(fs, 'maxGrazers', 100, 28000, 100).name('grazer ceiling');
  body.add(fs, 'maxPredators', 10, 4000, 10).name('predator ceiling');
  const brains = animalsFolder.addFolder('Brains and evolution').close();
  brains.add(fs, 'mutationRate', 0, 0.5, 0.005).name('mutation rate');
  brains.add(fs, 'mutationSize', 0, 1, 0.01).name('mutation size');
  brains.add(fs, 'learning').name('lifetime learning');
  brains.add(fs, 'learnRate', 0, 0.3, 0.005).name('learning rate');
  brains.add(fs, 'rewardScale', 0, 100, 1).name('reward scale');
  const pop = animalsFolder.addFolder('Population').close();
  pop.add(fs, 'huntSuccess', 0, 1, 0.01).name('hunt success');
  pop.add(fs, 'immigration').name('immigration');
  pop.add(fs, 'minGrazers', 0, 500, 1).name('grazer floor');
  pop.add(fs, 'minPredators', 0, 200, 1).name('predator floor');
  animalsFolder.add({ defaults: () => { Object.assign(fs, DEFAULT_FAUNA); refresh(); } }, 'defaults').name('reset animal parameters');

  const lookFolder = gui.addFolder('Look').close();
  lookFolder.add(look, 'view', VIEWS as unknown as string[]);
  lookFolder.add(look, 'stylized').name('X-Toon shading');
  lookFolder.add(look, 'shadows').name('terrain shadows');
  lookFolder.add(climate, 'shadowSoftness', 0.02, 0.6, 0.01).name('shadow softness');
  lookFolder.add(look, 'zMin', 1, 100, 1).name('detail from (m)');
  lookFolder.add(look, 'zRatio', 1.5, 30, 0.5).name('detail fade ratio');
  lookFolder.add(look, 'gain', 0.5, 2, 0.01).name('tone gain');
  lookFolder.add(look, 'bands', 1, 6, 1).name('tone bands').onChange(() => [0, 1, 2, 3].forEach((i) => look.writeTones(i)));
  for (const i of [0, 1, 2, 3]) {
    const f = lookFolder.addFolder(`${SEASON_NAMES[i]} tones`).close();
    for (const key of ['shadow', 'lit', 'haze'] as const) {
      const proxy = { c: toHex(look.tones[i][key]) };
      f.addColor(proxy, 'c').name(key).onChange((hex: string) => { fromHex(hex, look.tones[i][key]); look.writeTones(i); });
    }
  }

  // --- Frame loop ---
  let lastTime = performance.now();
  let fps = 0;
  let panelDue = 0;
  let lastSample = 0;
  const loop = (now: number) => {
    const realDt = Math.min((now - lastTime) / 1000, 0.25);
    lastTime = now;
    fps = fps * 0.95 + (realDt > 0 ? 1 / realDt : 0) * 0.05;

    const dpr = Math.min(window.devicePixelRatio, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

    const ticks = clock.advance(realDt);
    climate.upload(clock.tick, clock.tick + ticks, erosion.stepDt, erosion.settings.rainRate, realDt);
    seasonCtl.season = climate.season;
    look.upload(climate);
    frame.freezeCulling = look.freezeCulling;
    camera.update?.(realDt);

    const encoder = gpu.device.createCommandEncoder();
    world.run(encoder, clock.tick, ticks);
    clock.commit(ticks);
    census.request(encoder, now / 1000);
    let readingHeights = false;
    if (now / 1000 >= heightsDue) {
      readingHeights = heightReadback.request(encoder, (enc, staging) =>
        enc.copyTextureToBuffer({ texture: fields.height }, { buffer: staging, bytesPerRow: n * 4 }, [n, n]));
    }
    frame.render(encoder, context.getCurrentTexture(), camera, climate.sky,
      [terrain, flowers, animals, atmosphere.background], [atmosphere.overlay]);
    gpu.device.queue.submit([encoder.finish()]);
    flowers.afterSubmit();
    census.resolve();
    if (census.samples !== lastSample && census.fauna) {
      lastSample = census.samples;
      fauna.immigrate(census.fauna.alive, now / 1000);
    }
    if (readingHeights) {
      heightsDue = now / 1000 + 1;
      heightReadback.resolve((data) => heights.set(new Float32Array(data)));
    }

    if (now >= panelDue) {
      stages.refresh();
      panelDue = now + 250;
    }
    const simSeconds = clock.tick * erosion.stepDt;
    hud.textContent =
      `${fps.toFixed(0)} fps   grid ${config.grid}   seed ${config.seed}   ${climate.now} ${climate.airTemp.toFixed(0)} °C\n` +
      `tick ${clock.tick}   sim ${simSeconds.toFixed(1)} s   ${ticks} ticks/frame` +
      (clock.dropped ? `   dropped ${clock.dropped}` : '') +
      `\nflowers drawn: ${flowers.counts[0].toLocaleString()} near, ${flowers.counts[1].toLocaleString()} far`;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

main().catch((e: unknown) => fail(e instanceof Error ? e.message : String(e)));
