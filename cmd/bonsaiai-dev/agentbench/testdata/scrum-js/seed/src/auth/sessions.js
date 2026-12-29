// The tokens of logged-in users, in memory: a restart logs everyone out.

import { randomBytes } from 'node:crypto';

import { HOUR } from '../clock.js';

/** How long a session lasts after it is last used, in milliseconds. */
export const DEFAULT_TTL = 12 * HOUR;

export class Sessions {
  /**
   * @param {import('../clock.js').Clock} clock
   * @param {number} [ttl] how long a session lasts after its last use (DEFAULT_TTL if 0)
   */
  constructor(clock, ttl = DEFAULT_TTL) {
    this.clock = clock;
    this.ttl = ttl > 0 ? ttl : DEFAULT_TTL;
    /** @type {Map<string, {userId: number, expires: number}>} */
    this.byToken = new Map();
  }

  /** Starts a session for the user and returns its token. */
  create(userId) {
    const token = randomBytes(24).toString('hex');
    this.byToken.set(token, { userId, expires: this.clock.now().getTime() + this.ttl });
    return token;
  }

  /**
   * Returns the user of a token, and extends its session; null for a token it does not know
   * or whose session has expired.
   * @returns {number | null}
   */
  lookup(token) {
    const s = this.byToken.get(token);
    if (!s) {
      return null;
    }
    const now = this.clock.now().getTime();
    if (now >= s.expires) {
      this.byToken.delete(token);
      return null;
    }
    s.expires = now + this.ttl;
    return s.userId;
  }

  /** Ends the session of a token. */
  revoke(token) {
    this.byToken.delete(token);
  }

  /** The number of sessions, expired ones included until they are looked up. */
  get size() {
    return this.byToken.size;
  }
}
