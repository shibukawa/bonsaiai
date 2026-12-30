import { Action } from '../auth/roles.js';
import { invalid } from '../model/errors.js';
import { Item, Kind } from '../model/item.js';
import { normalizeLabels } from '../model/labels.js';
import { Role } from '../model/role.js';
import { Status } from '../model/workflow.js';
import { committedPoints } from '../report/points.js';
import { NotFoundError } from '../store/errors.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';

/**
 * @typedef {object} ItemInput what a new item is made of; no kind is a story
 * @property {string} title
 * @property {string} [description]
 * @property {string} [kind]
 * @property {number} [points]
 * @property {string[]} [labels]
 * @property {number} [assigneeId]
 */

/**
 * A change to an item: the fields that are not undefined. Its status, rank and sprint change
 * by their own methods. Unblocking an item clears its blocked reason.
 * @typedef {Partial<ItemInput> & {blocked?: boolean, blockedReason?: string}} ItemPatch
 */

export class Items extends Part {
  /** Returns the item with the ID. */
  get(actor, id) {
    allow(actor, Action.READ);
    return this.store.getItem(id);
  }

  /**
   * Adds an item to the bottom of a product's backlog, in status new.
   * @param {ItemInput} input
   */
  create(actor, productId, input) {
    allow(actor, Action.MANAGE_ITEMS);
    this.store.getProduct(productId);
    const now = this.now();
    const it = new Item({
      productId,
      title: String(input.title ?? '').trim(),
      description: input.description ?? '',
      kind: input.kind || Kind.STORY,
      status: Status.NEW,
      points: input.points ?? 0,
      assigneeId: input.assigneeId ?? 0,
      labels: input.labels ?? [],
      createdAt: now,
      updatedAt: now,
    });
    this.check(it);
    it.rank = this.svc.ranking.ranked(productId).length + 1;
    return this.store.createItem(it);
  }

  /**
   * Changes an item's fields. A story that is past new must stay estimated, and the points of
   * an item in a sprint must leave the sprint within its capacity.
   * @param {ItemPatch} patch
   */
  update(actor, id, patch) {
    allow(actor, Action.MANAGE_ITEMS);
    const it = this.store.getItem(id);
    if (it.status === Status.REMOVED) {
      throw conflict(`item ${id} is removed`);
    }
    const oldPoints = it.points;
    applyPatch(it, patch);
    this.check(it);
    if (it.kind === Kind.STORY && it.status !== Status.NEW && !it.estimated) {
      throw conflict(`a story that is ${it.status} must stay estimated`);
    }
    if (it.points !== oldPoints && it.sprintId !== 0) {
      this.checkCapacityChange(it, it.points - oldPoints);
    }
    it.updatedAt = this.now();
    this.store.updateItem(it);
    return it;
  }

  /** Removes an item from its backlog: it is kept, in status removed. */
  delete(actor, id) {
    return this.svc.workflow.change(actor, id, Status.REMOVED);
  }

  /** Validates an item a user wrote, normalizing its labels, and checks its assignee. */
  check(it) {
    it.validate();
    it.labels = normalizeLabels(it.labels);
    this.checkAssignee(it.assigneeId);
  }

  /** Checks that an item may be assigned to the user with the ID (0: nobody). */
  checkAssignee(id) {
    if (id === 0) {
      return;
    }
    let u;
    try {
      u = this.store.getUser(id);
    } catch (err) {
      if (err instanceof NotFoundError) {
        throw invalid('assignee_id', `no user has ID ${id}`);
      }
      throw err;
    }
    if (u.role === Role.VIEWER) {
      throw invalid('assignee_id', `${u.name} is a viewer and cannot be assigned work`);
    }
  }

  /**
   * Checks that the sprint of an item stays within its capacity when the item's points grow by
   * delta.
   */
  checkCapacityChange(it, delta) {
    const sp = this.store.getSprint(it.sprintId);
    if (!sp.open || delta <= 0) {
      return;
    }
    const committed = committedPoints(this.store.listItems(it.productId), sp.id) + delta;
    if (committed > sp.capacity) {
      throw conflict(`sprint "${sp.name}" would have ${committed} points, over its capacity of ${sp.capacity}`);
    }
  }
}

/** Copies the fields of a patch that are not undefined onto an item. */
function applyPatch(it, patch) {
  if (patch.title !== undefined) {
    it.title = patch.title.trim();
  }
  if (patch.description !== undefined) {
    it.description = patch.description;
  }
  if (patch.kind !== undefined) {
    it.kind = patch.kind;
  }
  if (patch.points !== undefined) {
    it.points = patch.points;
  }
  if (patch.labels !== undefined) {
    it.labels = patch.labels;
  }
  if (patch.assigneeId !== undefined) {
    it.assigneeId = patch.assigneeId;
  }
  if (patch.blockedReason !== undefined) {
    it.blockedReason = patch.blockedReason.trim();
  }
  if (patch.blocked !== undefined) {
    it.blocked = patch.blocked;
  }
  if (!it.blocked) {
    it.blockedReason = '';
  }
}
