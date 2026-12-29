import { Action } from '../auth/roles.js';
import { invalid } from '../model/errors.js';
import { Kind } from '../model/item.js';
import { SprintState } from '../model/sprint.js';
import { canTransition, Change, Status, validStatus } from '../model/workflow.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';
import { closeGap } from './ranking.js';

/** Moves items along their workflow. */
export class Workflow extends Part {
  /**
   * Moves an item along its workflow and records the move in its history:
   *
   * - new to ready, for a story once it is estimated;
   * - ready to in_progress, or done back to in_progress, while it is in the active sprint;
   * - in_progress to done;
   * - anything to removed, by the product owner alone: the item leaves the ranking and its
   *   sprint.
   *
   * Any other move is a conflict.
   */
  change(actor, id, to) {
    allow(actor, to === Status.REMOVED ? Action.REMOVE_ITEMS : Action.CHANGE_STATUS);
    if (!validStatus(to)) {
      throw invalid('status', `unknown status "${to}"`);
    }
    const it = this.store.getItem(id);
    this.checkTransition(it, to);
    if (to === Status.REMOVED) {
      return this.#remove(it);
    }
    const ch = this.setStatus(it, to);
    this.store.updateItem(it);
    this.store.addChange(ch);
    return it;
  }

  /** Throws why an item may not go to a status, or returns if it may. */
  checkTransition(it, to) {
    if (it.status === to) {
      throw conflict(`item ${it.id} is already ${to}`);
    }
    if (!canTransition(it.status, to)) {
      throw conflict(`item ${it.id} cannot go from ${it.status} to ${to}`);
    }
    if (to === Status.READY && it.kind === Kind.STORY && !it.estimated) {
      throw conflict(`story ${it.id} must be estimated before it is ready`);
    }
    if (to === Status.IN_PROGRESS) {
      if (it.sprintId === 0) {
        throw conflict(`item ${it.id} is in no sprint: plan it into the active sprint first`);
      }
      const sp = this.store.getSprint(it.sprintId);
      if (sp.state !== SprintState.ACTIVE) {
        throw conflict(`item ${it.id} is in sprint "${sp.name}", which is ${sp.state}, not active`);
      }
      this.#checkWipLimit(it);
    }
  }

  /** Throws if one more item of the product in progress would go past its WIP limit. */
  #checkWipLimit(it) {
    const { wipLimit } = this.store.getProduct(it.productId);
    if (wipLimit <= 0) {
      return;
    }
    const inProgress = this.store.listItems(it.productId).filter((o) => o.status === Status.IN_PROGRESS).length;
    if (inProgress >= wipLimit) {
      throw conflict(`${inProgress} items are in progress, the WIP limit of the product: finish one first`);
    }
  }

  /** Changes an item's status and returns the change to record. */
  setStatus(it, to) {
    const ch = new Change({ itemId: it.id, from: it.status, to, at: this.now() });
    it.status = to;
    it.updatedAt = ch.at;
    return ch;
  }

  /**
   * Takes an item out of its backlog: it becomes removed, loses its rank (the items below move
   * up) and leaves its sprint.
   */
  #remove(it) {
    const others = this.svc.ranking.ranked(it.productId).filter((o) => o.id !== it.id);
    const changed = closeGap(others, it.rank);
    const ch = this.setStatus(it, Status.REMOVED);
    it.rank = 0;
    it.sprintId = 0;
    this.store.updateItems([...changed, it]);
    this.store.addChange(ch);
    return it;
  }
}
