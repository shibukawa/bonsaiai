import { invalid } from './errors.js';
import { requireText, MAX_TITLE_LEN } from './text.js';

/** The most hours a task may have left. */
export const MAX_REMAINING = 1000;

/** A piece of the work on an item, with the hours that remain of it. */
export class Task {
  constructor({ id = 0, itemId = 0, title = '', done = false, remaining = 0 } = {}) {
    this.id = id;
    this.itemId = itemId;
    this.title = title;
    this.done = done;
    this.remaining = remaining;
  }

  /** Checks the task's fields. */
  validate() {
    requireText('title', this.title, MAX_TITLE_LEN);
    if (!Number.isInteger(this.remaining) || this.remaining < 0 || this.remaining > MAX_REMAINING) {
      throw invalid('remaining', `must be between 0 and ${MAX_REMAINING} hours`);
    }
    if (this.done && this.remaining !== 0) {
      throw invalid('remaining', 'a done task has no hours left');
    }
  }

  clone() {
    return new Task(this);
  }

  toJSON() {
    return { id: this.id, item_id: this.itemId, title: this.title, done: this.done, remaining: this.remaining };
  }

  static fromJSON(o) {
    return new Task({ id: o.id, itemId: o.item_id, title: o.title, done: o.done, remaining: o.remaining });
  }
}
