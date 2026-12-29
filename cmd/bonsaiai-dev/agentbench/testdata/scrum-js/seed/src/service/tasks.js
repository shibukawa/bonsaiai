import { Action } from '../auth/roles.js';
import { Task } from '../model/task.js';
import { Status } from '../model/workflow.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';

/**
 * @typedef {object} TaskInput what a new task is made of
 * @property {string} title
 * @property {number} [remaining] hours
 */

/**
 * A change to a task: the fields that are not undefined. A task marked done has no hours left,
 * unless the same patch says otherwise (which is invalid).
 * @typedef {object} TaskPatch
 * @property {string} [title]
 * @property {boolean} [done]
 * @property {number} [remaining]
 */

export class Tasks extends Part {
  /** Returns the tasks of an item. */
  list(actor, itemId) {
    allow(actor, Action.READ);
    this.store.getItem(itemId);
    return this.store.listTasks(itemId);
  }

  /**
   * Adds a task to an item that is not removed.
   * @param {TaskInput} input
   */
  create(actor, itemId, input) {
    allow(actor, Action.MANAGE_TASKS);
    const it = this.store.getItem(itemId);
    if (it.status === Status.REMOVED) {
      throw conflict(`item ${itemId} is removed`);
    }
    const t = new Task({ itemId, title: String(input.title ?? '').trim(), remaining: input.remaining ?? 0 });
    t.validate();
    return this.store.createTask(t);
  }

  /**
   * Changes a task.
   * @param {TaskPatch} patch
   */
  update(actor, id, patch) {
    allow(actor, Action.MANAGE_TASKS);
    const t = this.store.getTask(id);
    if (patch.title !== undefined) {
      t.title = patch.title.trim();
    }
    if (patch.remaining !== undefined) {
      t.remaining = patch.remaining;
    }
    if (patch.done !== undefined) {
      t.done = patch.done;
      if (t.done && patch.remaining === undefined) {
        t.remaining = 0;
      }
    }
    t.validate();
    this.store.updateTask(t);
    return t;
  }

  /** Deletes a task. */
  delete(actor, id) {
    allow(actor, Action.MANAGE_TASKS);
    this.store.deleteTask(id);
  }
}
