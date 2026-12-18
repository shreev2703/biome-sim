import { describe, expect, it } from 'vitest';
import { FixedStepClock } from '../src/core/clock';

const run = (clock: FixedStepClock, frames: number[]) => {
  for (const dt of frames) clock.commit(clock.advance(dt));
  return clock.tick;
};

describe('FixedStepClock', () => {
  it('runs the same ticks for the same real time at any frame rate', () => {
    const opts = { ticksPerSecond: 120, maxTicksPerFrame: 100 };
    const at30 = run(new FixedStepClock(opts), Array(30).fill(1 / 30));
    const at144 = run(new FixedStepClock(opts), Array(144).fill(1 / 144));
    expect(at30).toBe(120);
    expect(Math.abs(at144 - 120)).toBeLessThanOrEqual(1); // float rounding of 1/144
  });

  it('carries fractional ticks across frames', () => {
    const clock = new FixedStepClock({ ticksPerSecond: 10, maxTicksPerFrame: 10 });
    expect(clock.advance(0.05)).toBe(0);
    expect(clock.advance(0.05)).toBe(1);
  });

  it('caps a slow frame and counts what it dropped', () => {
    const clock = new FixedStepClock({ ticksPerSecond: 100, maxTicksPerFrame: 4 });
    expect(clock.advance(0.1)).toBe(4);
    expect(clock.dropped).toBe(6);
  });

  it('ignores huge gaps such as a hidden tab', () => {
    const clock = new FixedStepClock({ ticksPerSecond: 100, maxTicksPerFrame: 1000 });
    expect(clock.advance(60)).toBe(25); // clamped to 0.25 s
  });

  it('pauses at speed 0 and scales with speed', () => {
    const clock = new FixedStepClock({ ticksPerSecond: 100, maxTicksPerFrame: 1000 });
    clock.speed = 0;
    expect(clock.advance(0.1)).toBe(0);
    clock.speed = 2;
    expect(clock.advance(0.1)).toBe(20);
  });

  it('reset clears tick, remainder and drops', () => {
    const clock = new FixedStepClock({ ticksPerSecond: 10, maxTicksPerFrame: 1 });
    clock.commit(clock.advance(0.25));
    clock.reset();
    expect([clock.tick, clock.dropped, clock.advance(0.05)]).toEqual([0, 0, 0]);
  });
});
