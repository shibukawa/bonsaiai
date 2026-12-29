import { Action } from '../auth/roles.js';
import { Status } from '../model/workflow.js';
import { committedPoints } from '../report/points.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';
import { byRank } from './ranking.js';

/** Plans items into sprints and takes them out. */
export class Planning extends Part {
  /**
   * Plans an item into a sprint. The item must be of the sprint's product, ready (or in
   * progress) and in no sprint; the sprint must be planned or active and stay within its
   * capacity.
   */
  add(actor, sprintId, itemId) {
    allow(actor, Action.MANAGE_SPRINTS);
    const sp = this.store.getSprint(sprintId);
    const it = this.store.getItem(itemId);
    this.checkPlanning(sp, it);
    it.sprintId = sp.id;
    it.updatedAt = this.now();
    this.store.updateItem(it);
    return it;
  }

  /** Throws why an item may not go into a sprint, or returns if it may. */
  checkPlanning(sp, it) {
    if (it.productId !== sp.productId) {
      throw conflict(`item ${it.id} is of another product than sprint "${sp.name}"`);
    }
    if (!sp.open) {
      throw conflict(`sprint "${sp.name}" is closed`);
    }
    if (it.sprintId === sp.id) {
      throw conflict(`item ${it.id} is already in sprint "${sp.name}"`);
    }
    if (it.sprintId !== 0) {
      throw conflict(`item ${it.id} is already in sprint ${it.sprintId}`);
    }
    if (it.status !== Status.READY && it.status !== Status.IN_PROGRESS) {
      throw conflict(`item ${it.id} is ${it.status}: only a ready item can be planned`);
    }
    const committed = committedPoints(this.store.listItems(sp.productId), sp.id) + it.points;
    if (committed > sp.capacity) {
      throw conflict(`sprint "${sp.name}" would have ${committed} points, over its capacity of ${sp.capacity}`);
    }
  }

  /**
   * Takes an item out of a sprint that is not closed, back to the backlog alone. Only an item
   * not yet started may leave: one in progress or done stays.
   */
  remove(actor, sprintId, itemId) {
    allow(actor, Action.MANAGE_SPRINTS);
    const sp = this.store.getSprint(sprintId);
    const it = this.store.getItem(itemId);
    if (it.sprintId !== sp.id) {
      throw conflict(`item ${it.id} is not in sprint "${sp.name}"`);
    }
    if (!sp.open) {
      throw conflict(`sprint "${sp.name}" is closed`);
    }
    if (it.status !== Status.READY) {
      throw conflict(`item ${it.id} is ${it.status} and stays in its sprint`);
    }
    it.sprintId = 0;
    it.updatedAt = this.now();
    this.store.updateItem(it);
    return it;
  }

  /** Returns the items planned into a sprint, in backlog order. */
  items(actor, sprintId) {
    allow(actor, Action.READ);
    return this.itemsOf(this.store.getSprint(sprintId));
  }

  /** Returns the items of a sprint, in backlog order. */
  itemsOf(sp) {
    return this.store
      .listItems(sp.productId)
      .filter((it) => it.sprintId === sp.id && it.status !== Status.REMOVED)
      .sort(byRank);
  }
}
