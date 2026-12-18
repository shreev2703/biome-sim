// Season clock math, pure. env.wgsl implements the same functions; tests pin them down.
//
// The year is a value in [0, 1): season i covers [i / 4, (i + 1) / 4). Seasons can have
// different lengths in ticks, so advancing walks season by season.

export const SEASON_NAMES = ['spring', 'summer', 'fall', 'winter'] as const;
export type SeasonName = (typeof SEASON_NAMES)[number];

/** Season value after `elapsed` ticks from `start`, with season i lasting lengths[i] ticks. */
export function advanceSeason(start: number, elapsed: number, lengths: readonly number[]): number {
  let v = ((start % 1) + 1) % 1;
  const year = lengths.reduce((a, b) => a + b, 0);
  if (!(year > 0) || elapsed <= 0) return v;
  let left = elapsed % year;
  for (let k = 0; k < 5 && left > 0; k++) {
    const i = Math.min(3, Math.floor(v * 4));
    const end = (i + 1) / 4;
    const ticksToEnd = (end - v) * 4 * lengths[i];
    if (left < ticksToEnd) {
      v += left / (4 * lengths[i]);
      left = 0;
    } else {
      v = end % 1;
      left -= ticksToEnd;
    }
  }
  return v;
}

/** The two seasons to blend at value v and the eased weight of the second. */
export function seasonBlend(v: number): { i: number; j: number; t: number } {
  // Season i is "pure" at the middle of its quarter and blends toward the next after it.
  const x = (((v - 0.125) % 1) + 1) % 1 * 4;
  const i = Math.floor(x) % 4;
  const f = x - Math.floor(x);
  return { i, j: (i + 1) % 4, t: f * f * (3 - 2 * f) };
}

export function nearestSeason(v: number): number {
  return Math.floor((((v % 1) + 1) % 1) * 4) % 4;
}

export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const lerp3 = (a: readonly number[], b: readonly number[], t: number) => a.map((x, k) => lerp(x, b[k], t));
