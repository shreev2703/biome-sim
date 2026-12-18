import { describe, expect, it } from 'vitest';
import { DEFAULT_CONFIG, cellSize, parseConfig } from '../src/core/config';

describe('parseConfig', () => {
  it('returns defaults for an empty query', () => {
    expect(parseConfig('')).toEqual(DEFAULT_CONFIG);
  });

  it('applies overrides and ignores unknown keys', () => {
    const c = parseConfig('?grid=1024&seed=7&foo=bar');
    expect(c.grid).toBe(1024);
    expect(c.seed).toBe(7);
    expect(cellSize(c)).toBeCloseTo(100 / 1024);
  });

  it.each([
    ['grid=500', /multiple of 8/],
    ['grid=8192', /multiple of 8/],
    ['seed=-1', /seed/],
    ['seed=1.5', /seed/],
    ['seaLevel=1', /seaLevel/],
    ['grid=abc', /not a number/],
    ['grid=', /not a number/],
  ])('rejects %s', (query, message) => {
    expect(() => parseConfig(query)).toThrow(message);
  });
});
