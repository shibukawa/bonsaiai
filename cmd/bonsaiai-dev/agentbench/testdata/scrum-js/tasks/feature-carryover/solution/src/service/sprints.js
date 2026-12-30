import { Action } from '../auth/roles.js';
import { Sprint, SprintState } from '../model/sprint.js';
import { Status } from '../model/workflow.js';
import { committedPoints } from '../report/points.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';
import { liftToTop } from './ranking.js';

/**
 * @typedef {object} SprintInput what a new sprint is made of
 * @property {string} name
 * @property {string} [goal]
 * @property {string} start YYYY-MM-DD
 * @property {string} end YYYY-MM-DD
 * @property {number} capacity
 */

export class Sprints extends Part {
  /** Returns the sprints of a product, by their start date. */
  list(actor, productId) {
    allow(actor, Action.READ);
    this.store.getProduct(productId);
    return this.store
      .listSprints(productId)
      .sort((a, b) => (a.start === b.start ? a.id - b.id : a.start < b.start ? -1 : 1));
  }

  /** Returns the sprint with the ID. */
  get(actor, id) {
    allow(actor, Action.READ);
    return this.store.getSprint(id);
  }

  /**
   * Adds a planned sprint to a product.
   * @param {SprintInput} input
   */
  create(actor, productId, input) {
    allow(actor, Action.MANAGE_SPRINTS);
    this.store.getProduct(productId);
    const sp = new Sprint({
      productId,
      name: String(input.name ?? '').trim(),
      goal: input.goal ?? '',
      start: input.start ?? '',
      end: input.end ?? '',
      state: SprintState.PLANNED,
      capacity: input.capacity ?? 0,
    });
    sp.validate();
    return this.store.createSprint(sp);
  }

  /**
   * Changes a sprint that is not closed: the fields of patch that are not undefined. Its
   * capacity may not drop below the points already planned into it.
   * @param {Partial<SprintInput>} patch
   */
  update(actor, id, patch) {
    allow(actor, Action.MANAGE_SPRINTS);
    const sp = this.store.getSprint(id);
    if (sp.state === SprintState.CLOSED) {
      throw conflict(`sprint "${sp.name}" is closed`);
    }
    if (patch.name !== undefined) sp.name = patch.name.trim();
    if (patch.goal !== undefined) sp.goal = patch.goal;
    if (patch.start !== undefined) sp.start = patch.start;
    if (patch.end !== undefined) sp.end = patch.end;
    if (patch.capacity !== undefined) sp.capacity = patch.capacity;
    sp.validate();
    const committed = committedPoints(this.store.listItems(sp.productId), sp.id);
    if (committed > sp.capacity) {
      throw conflict(`sprint "${sp.name}" already has ${committed} points, more than a capacity of ${sp.capacity}`);
    }
    this.store.updateSprint(sp);
    return sp;
  }

  /** Makes a planned sprint active. A product has one active sprint at a time. */
  start(actor, id) {
    allow(actor, Action.MANAGE_SPRINTS);
    const sp = this.store.getSprint(id);
    if (sp.state !== SprintState.PLANNED) {
      throw conflict(`sprint "${sp.name}" is ${sp.state}: only a planned sprint can start`);
    }
    const active = this.active(sp.productId);
    if (active) {
      throw conflict(`sprint "${active.name}" of this product is already active`);
    }
    sp.state = SprintState.ACTIVE;
    this.store.updateSprint(sp);
    return sp;
  }

  /**
   * Closes an active sprint. Its items that are not done go back to the backlog: out of the
   * sprint, ready, and at the top of the ranking in the order they had.
   */
  close(actor, id) {
    allow(actor, Action.MANAGE_SPRINTS);
    const sp = this.store.getSprint(id);
    if (sp.state !== SprintState.ACTIVE) {
      throw conflict(`sprint "${sp.name}" is ${sp.state}: only an active sprint can close`);
    }

    let items = this.svc.ranking.ranked(sp.productId);
    const back = new Set();
    const carried = [];
    const history = [];
    const now = this.now();
    for (const it of items) {
      if (it.sprintId !== sp.id || it.status === Status.DONE) {
        continue;
      }
      back.add(it.id);
      carried.push(it.id);
      if (it.status !== Status.READY) {
        history.push(this.svc.workflow.setStatus(it, Status.READY));
      }
      it.sprintId = 0;
      it.updatedAt = now;
    }
    if (back.size > 0) {
      items = liftToTop(items, (it) => back.has(it.id));
      this.store.updateItems(items);
      for (const ch of history) {
        this.store.addChange(ch);
      }
    }
    sp.state = SprintState.CLOSED;
    sp.carriedOver = carried;
    this.store.updateSprint(sp);
    return sp;
  }

  /** Returns the active sprint of a product, or null if it has none. */
  active(productId) {
    return this.store.listSprints(productId).find((sp) => sp.state === SprintState.ACTIVE) ?? null;
  }
}
