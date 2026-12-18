import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { defineParams } from '../src/core/params';
import { Env } from '../src/sim/climate';
import { FaunaParams, BRAIN_STRIDE } from '../src/sim/fauna/fauna';
import { VegParams } from '../src/sim/vegetation/vegetation';
import { LookParams } from '../src/render/look';
import { decodeFaunaStats } from '../src/ui/census';

const read = (path: string) => readFileSync(new URL(`../src/${path}`, import.meta.url), 'utf8');

describe('vector fields', () => {
  const P = defineParams('Vecs', { a: 'f32', v: 'vec2f', w: 'vec4f', b: 'u32' });

  it('aligns vec2f to 8 and vec4f to 16 bytes', () => {
    const view = new DataView(P.pack({ a: 1, v: [2, 3], w: [4, 5, 6, 7], b: 8 }));
    expect(view.getFloat32(0, true)).toBe(1);
    expect(view.getFloat32(8, true)).toBe(2);
    expect(view.getFloat32(12, true)).toBe(3);
    expect([16, 20, 24, 28].map((o) => view.getFloat32(o, true))).toEqual([4, 5, 6, 7]);
    expect(view.getUint32(32, true)).toBe(8);
    expect(P.byteSize).toBe(48);
  });

  it('rejects vectors of the wrong length', () => {
    expect(() => P.pack({ a: 1, v: [2], w: [4, 5, 6, 7], b: 8 } as never)).toThrow();
  });
});

// Every `X.field` a shader reads must exist in the struct the TS side packs.
const cases: [string, { fields: object }, string, string[]][] = [
  ['Env', Env, 'E', ['shaders/env.wgsl', 'render/terrain.wgsl', 'render/atmosphere.wgsl', 'render/flowers.wgsl', 'sim/fauna/fauna.wgsl', 'sim/vegetation/vegetation.wgsl', 'sim/weather/weather.wgsl']],
  ['FaunaParams', FaunaParams, 'F', ['sim/fauna/fauna.wgsl']],
  ['VegParams', VegParams, 'V', ['sim/vegetation/vegetation.wgsl', 'sim/vegetation/plants_lib.wgsl']],
  ['LookParams', LookParams, 'L', ['render/terrain.wgsl', 'render/flowers.wgsl', 'render/look.ts']],
];

describe.each(cases)('%s', (_name, struct, prefix, files) => {
  it('declares every field its shaders read', () => {
    const fields = Object.keys(struct.fields);
    let count = 0;
    for (const file of files) {
      for (const m of read(file).matchAll(new RegExp(`\\b${prefix}\\.(\\w+)`, 'g'))) {
        count++;
        expect(fields, `${file}: ${prefix}.${m[1]}`).toContain(m[1]);
      }
    }
    expect(count).toBeGreaterThan(0);
  });
});

describe('fauna layout', () => {
  it('brain slots hold the genome and the plastic layer', () => {
    const [ni, nh, no] = [14, 10, 4];
    const genome = nh * ni + nh + no * nh + no + 1;
    expect(BRAIN_STRIDE).toBeGreaterThanOrEqual(genome + no * nh);
  });

  it('decodes the stats buffer', () => {
    const u = new Uint32Array(16);
    u.set([100, 10, 5, 1, 3, 2, 0, 1, 7, 50, 9, 0, 250, 30, 60000, 4000]);
    const s = decodeFaunaStats(u);
    expect(s.alive).toEqual([100, 10]);
    expect(s.eaten).toBe(7);
    expect(s.maxGeneration).toBe(9);
    expect(s.meanGeneration).toEqual([2.5, 3]);
    expect(s.meanEnergy[0]).toBeCloseTo(0.6);
    expect(s.meanEnergy[1]).toBeCloseTo(0.4);
  });
});
