// Fixed-step simulation clock.
//
// The simulation advances in whole ticks of a fixed length, never by frame time, so a
// run gives the same result at 30 FPS, 144 FPS, or headless. Real time only decides how
// many ticks to run this frame.

export interface ClockOptions {
  /** Ticks per real second at speed 1. */
  ticksPerSecond: number;
  /** Most ticks one advance() may return; the remainder is dropped, not banked. */
  maxTicksPerFrame: number;
}

export class FixedStepClock {
  /** Ticks run since the last reset. The simulation's only notion of time. */
  tick = 0;
  /** Real-time multiplier; 0 pauses. */
  speed = 1;
  /** Ticks dropped because a frame wanted more than maxTicksPerFrame. */
  dropped = 0;

  private accumulator = 0;

  constructor(private readonly options: ClockOptions) {}

  /**
   * Feeds real elapsed seconds and returns how many ticks to run now.
   * The caller must run exactly that many and then call commit(n).
   */
  advance(realSeconds: number): number {
    if (!(realSeconds > 0) || this.speed <= 0) return 0;
    // A tab that was hidden for minutes reports a huge delta; never try to catch up on it.
    const clamped = Math.min(realSeconds, 0.25);
    this.accumulator += clamped * this.speed * this.options.ticksPerSecond;
    let n = Math.floor(this.accumulator);
    this.accumulator -= n;
    if (n > this.options.maxTicksPerFrame) {
      this.dropped += n - this.options.maxTicksPerFrame;
      n = this.options.maxTicksPerFrame;
    }
    return n;
  }

  /** Records that n ticks were run. */
  commit(n: number) {
    this.tick += n;
  }

  reset() {
    this.tick = 0;
    this.accumulator = 0;
    this.dropped = 0;
  }
}
