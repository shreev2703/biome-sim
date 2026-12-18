import { describe, expect, it } from 'vitest';
import { advanceSeason, nearestSeason, seasonBlend } from '../src/sim/season_math';

describe('season clock', () => {
  const even = [100, 100, 100, 100];

  it('each season is pure at the middle of its quarter', () => {
    for (let i = 0; i < 4; i++) {
      const b = seasonBlend(i / 4 + 0.125);
      expect(b.i).toBe(i);
      expect(b.t).toBeCloseTo(0, 6);
    }
  });

  it('blends halfway at a season boundary', () => {
    const b = seasonBlend(0.25); // spring -> summer
    expect([b.i, b.j]).toEqual([0, 1]);
    expect(b.t).toBeCloseTo(0.5, 6);
    expect(seasonBlend(0)).toMatchObject({ i: 3, j: 0 }); // winter -> spring wraps
  });

  it('advances by ticks and wraps around the year', () => {
    expect(advanceSeason(0, 100, even)).toBeCloseTo(0.25, 9);
    expect(advanceSeason(0.9, 100, even)).toBeCloseTo(0.15, 9);
    expect(advanceSeason(0.3, 400, even)).toBeCloseTo(0.3, 9);
  });

  it('respects uneven season lengths', () => {
    const lengths = [100, 300, 100, 100];
    // 100 ticks finish spring, then 150 of summer's 300 is half of summer.
    expect(advanceSeason(0, 250, lengths)).toBeCloseTo(0.375, 9);
  });

  it('is additive: two steps equal one long step', () => {
    const lengths = [37, 120, 64, 90];
    const once = advanceSeason(0.6, 333, lengths);
    const twice = advanceSeason(advanceSeason(0.6, 200, lengths), 133, lengths);
    expect(twice).toBeCloseTo(once, 9);
  });

  it('names the season a value falls in', () => {
    expect([0, 0.3, 0.6, 0.99, 1.1].map(nearestSeason)).toEqual([0, 1, 2, 3, 0]);
  });
});
