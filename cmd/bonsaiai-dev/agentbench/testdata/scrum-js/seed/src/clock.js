// The service's idea of the time, so that tests can set it.

/**
 * @typedef {object} Clock
 * @property {() => Date} now the current time
 */

/** The clock of the machine. */
export class SystemClock {
  now() {
    return new Date();
  }
}

/** A clock that stands still until it is set or advanced. */
export class FakeClock {
  /** @param {Date} t the time it reads */
  constructor(t) {
    this.t = new Date(t);
  }

  now() {
    return new Date(this.t);
  }

  /** Moves the clock to t. */
  set(t) {
    this.t = new Date(t);
  }

  /** Moves the clock forward by ms milliseconds. */
  advance(ms) {
    this.t = new Date(this.t.getTime() + ms);
  }
}

/** Durations in milliseconds, for advance and for session lifetimes. */
export const MINUTE = 60 * 1000;
export const HOUR = 60 * MINUTE;
export const DAY = 24 * HOUR;
