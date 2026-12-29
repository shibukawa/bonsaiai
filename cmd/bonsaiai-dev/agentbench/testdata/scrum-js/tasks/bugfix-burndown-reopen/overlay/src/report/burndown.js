import { endOf } from '../model/date.js';
import { Status } from '../model/workflow.js';
import { committedPoints, inSprint, round2 } from './points.js';

/**
 * @typedef {object} BurndownDay one day of a burndown chart
 * @property {string} date
 * @property {number | null} remaining the points not done at the end of the day; null for a
 *   day still to come
 * @property {number} ideal where the line would be if the work went down evenly to 0 on the
 *   last day
 */

/** The work left in a sprint, day by day. */
export class Burndown {
  /**
   * @param {number} sprintId
   * @param {number} total
   * @param {BurndownDay[]} days
   */
  constructor(sprintId, total, days) {
    this.sprintId = sprintId;
    this.total = total;
    this.days = days;
  }

  toJSON() {
    return { sprint_id: this.sprintId, total: this.total, days: this.days };
  }
}

/**
 * Returns the burndown of a sprint: for each of its days, the points of its items not yet
 * done at the end of that day. Whether an item was done is read from its history of status
 * changes (a Map by item ID). Days after today have no remaining points.
 * @param {import('../model/sprint.js').Sprint} sprint
 * @param {import('../model/item.js').Item[]} items
 * @param {Map<number, import('../model/workflow.js').Change[]>} history
 * @param {string} today
 */
export function computeBurndown(sprint, items, history, today) {
  const planned = inSprint(items, sprint.id);
  const total = committedPoints(items, sprint.id);
  const days = sprint.days();
  return new Burndown(
    sprint.id,
    total,
    days.map((date, i) => {
      let remaining = null;
      if (date <= today) {
        remaining = 0;
        for (const it of planned) {
          if (!doneBy(history.get(it.id) ?? [], endOf(date))) {
            remaining += it.points;
          }
        }
      }
      return { date, remaining, ideal: ideal(total, i, days.length) };
    }),
  );
}

/**
 * Reports whether an item whose history is changes was done just before the instant t:
 * whether the last change before t took it to done.
 * @param {import('../model/workflow.js').Change[]} changes
 * @param {Date} t
 */
export function doneBy(changes, t) {
  let done = false;
  for (const c of changes) {
    if (c.at >= t) {
      break;
    }
    done = done || c.to === Status.DONE;
  }
  return done;
}

/** Returns the points of the ideal line on day i of n. */
function ideal(total, i, n) {
  if (n <= 1) {
    return 0;
  }
  return round2((total * (n - 1 - i)) / (n - 1));
}
