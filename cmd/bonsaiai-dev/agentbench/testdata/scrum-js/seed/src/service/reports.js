import { Action } from '../auth/roles.js';
import { invalid } from '../model/errors.js';
import { computeBurndown } from '../report/burndown.js';
import { DEFAULT_VELOCITY_WINDOW } from '../report/points.js';
import { summarize } from '../report/summary.js';
import { computeVelocity } from '../report/velocity.js';
import { allow, Part } from './part.js';

/** The most sprints a velocity may be the mean of. */
export const MAX_VELOCITY_WINDOW = 20;

export class Reports extends Part {
  /**
   * Returns the velocity of a product over its last n closed sprints (DEFAULT_VELOCITY_WINDOW
   * if n is 0).
   */
  velocity(actor, productId, n = 0) {
    allow(actor, Action.READ);
    if (n === 0) {
      n = DEFAULT_VELOCITY_WINDOW;
    }
    if (!Number.isInteger(n) || n < 1 || n > MAX_VELOCITY_WINDOW) {
      throw invalid('sprints', `must be between 1 and ${MAX_VELOCITY_WINDOW}`);
    }
    this.store.getProduct(productId);
    return computeVelocity(this.store.listSprints(productId), this.store.listItems(productId), n);
  }

  /** Returns the burndown of a sprint up to today. */
  burndown(actor, sprintId) {
    allow(actor, Action.READ);
    const sp = this.store.getSprint(sprintId);
    const items = this.svc.planning.itemsOf(sp);
    const history = new Map(items.map((it) => [it.id, this.store.changes(it.id)]));
    return computeBurndown(sp, items, history, this.svc.today());
  }

  /** Returns the summary of a sprint. */
  summary(actor, sprintId) {
    allow(actor, Action.READ);
    const sp = this.store.getSprint(sprintId);
    const items = this.svc.planning.itemsOf(sp);
    const tasks = new Map(items.map((it) => [it.id, this.store.listTasks(it.id)]));
    return summarize(sp, items, tasks);
  }
}
