import { SprintState } from '../model/sprint.js';
import { DEFAULT_VELOCITY_WINDOW, donePoints, round2 } from './points.js';

/**
 * @typedef {object} SprintPoints what one closed sprint got done
 * @property {number} sprintId
 * @property {string} name
 * @property {string} end
 * @property {number} points
 */

/** The mean of the points done in a product's last closed sprints. */
export class Velocity {
  /**
   * @param {number} window the number of sprints asked for
   * @param {SprintPoints[]} sprints those the mean is taken over, the most recent first
   * @param {number} mean points per sprint, 0 when no sprint is closed
   */
  constructor(window, sprints, mean) {
    this.window = window;
    this.sprints = sprints;
    this.mean = mean;
  }

  toJSON() {
    return {
      window: this.window,
      sprints: this.sprints.map((s) => ({ sprint_id: s.sprintId, name: s.name, end: s.end, points: s.points })),
      velocity: this.mean,
    };
  }
}

/**
 * Returns the velocity of the last n closed sprints of a product, given its sprints and its
 * items. Sprints are ordered by their end date; only closed ones count, and when fewer than n
 * are closed the mean is over those there are.
 */
export function computeVelocity(sprints, items, n = DEFAULT_VELOCITY_WINDOW) {
  if (!(n > 0)) {
    n = DEFAULT_VELOCITY_WINDOW;
  }
  const closed = sprints
    .filter((s) => s.state === SprintState.CLOSED)
    .sort((a, b) => (a.end === b.end ? b.id - a.id : a.end < b.end ? 1 : -1))
    .slice(0, n);

  let total = 0;
  const done = closed.map((s) => {
    const points = donePoints(items, s.id);
    total += points;
    return { sprintId: s.id, name: s.name, end: s.end, points };
  });
  const mean = closed.length > 0 ? round2(total / closed.length) : 0;
  return new Velocity(n, done, mean);
}
