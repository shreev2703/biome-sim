import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { defineParams } from '../src/core/params';
import { ErosionParams } from '../src/sim/erosion/erosion';

describe('defineParams', () => {
  const P = defineParams('Test', { a: 'f32', b: 'u32', c: 'i32' });

  it('generates a matching WGSL struct', () => {
    expect(P.wgsl).toBe('struct Test {\n  a: f32,\n  b: u32,\n  c: i32,\n}\n');
  });

  it('rounds size up to 16 bytes', () => {
    expect(P.byteSize).toBe(16);
    expect(defineParams('Five', { a: 'f32', b: 'f32', c: 'f32', d: 'f32', e: 'f32' }).byteSize).toBe(32);
  });

  it('packs fields in declaration order with their types', () => {
    const view = new DataView(P.pack({ a: 1.5, b: 0xffffffff, c: -3 }));
    expect(view.getFloat32(0, true)).toBe(1.5);
    expect(view.getUint32(4, true)).toBe(0xffffffff);
    expect(view.getInt32(8, true)).toBe(-3);
  });

  it('rejects missing or non-finite values', () => {
    expect(() => P.pack({ a: NaN, b: 0, c: 0 })).toThrow(/Test\.a/);
    expect(() => P.pack({ a: 0, c: 0 } as never)).toThrow(/Test\.b/);
  });

  it('rejects names that would break the generated WGSL', () => {
    expect(() => defineParams('lower', { a: 'f32' })).toThrow();
    expect(() => defineParams('Ok', { 'a-b': 'f32' })).toThrow();
  });
});

describe('ErosionParams', () => {
  it('declares every field the erosion shader reads', () => {
    const shader = readFileSync(new URL('../src/sim/erosion/erosion.wgsl', import.meta.url), 'utf8');
    const used = new Set([...shader.matchAll(/\bP\.(\w+)/g)].map((m) => m[1]));
    expect(used.size).toBeGreaterThan(10);
    for (const field of used) expect(Object.keys(ErosionParams.fields)).toContain(field);
  });
});
