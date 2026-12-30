// The workflow an item's status follows, and the history of its moves.

import { formatTime, parseTime } from './time.js';

/**
 * Where an item is in its workflow.
 * @enum {string}
 */
export const Status = Object.freeze({
  NEW: 'new',
  READY: 'ready',
  IN_PROGRESS: 'in_progress',
  DONE: 'done',
  REMOVED: 'removed',
});

/** Every status, in workflow order. */
export const STATUSES = Object.freeze(Object.values(Status));

/** Reports whether s is one of STATUSES. */
export function validStatus(s) {
  return STATUSES.includes(s);
}

/** Reports whether work remains on an item in status s: it is neither done nor removed. */
export function isOpen(s) {
  return s === Status.NEW || s === Status.READY || s === Status.IN_PROGRESS;
}

/**
 * The moves the workflow allows, besides removal, which any status but removed itself may
 * make.
 */
const transitions = {
  [Status.NEW]: [Status.READY],
  [Status.READY]: [Status.IN_PROGRESS],
  [Status.IN_PROGRESS]: [Status.DONE],
  [Status.DONE]: [Status.IN_PROGRESS],
};

/**
 * Reports whether the workflow lets an item go from one status to another. It says nothing of
 * the conditions of a move (an estimate, a sprint, a role), which the service checks.
 */
export function canTransition(from, to) {
  if (from === Status.REMOVED || !validStatus(from) || !validStatus(to)) {
    return false;
  }
  if (to === Status.REMOVED) {
    return true;
  }
  return (transitions[from] ?? []).includes(to);
}

/** One move of an item's status. An item's changes, in order, are its history. */
export class Change {
  constructor({ itemId, from, to, at }) {
    this.itemId = itemId;
    this.from = from;
    this.to = to;
    this.at = at;
  }

  toJSON() {
    return { item_id: this.itemId, from: this.from, to: this.to, at: formatTime(this.at) };
  }

  static fromJSON(o) {
    return new Change({ itemId: o.item_id, from: o.from, to: o.to, at: parseTime(o.at) });
  }
}
