import { invalid } from './errors.js';
import { normalizeLabel, normalizeLabels } from './labels.js';
import { limitText, requireText, MAX_DESCRIPTION_LEN, MAX_TITLE_LEN } from './text.js';
import { formatTime, parseTime } from './time.js';
import { Status, validStatus } from './workflow.js';

/**
 * What sort of work an item is.
 * @enum {string}
 */
export const Kind = Object.freeze({
  STORY: 'story',
  BUG: 'bug',
  CHORE: 'chore',
});

/** Every kind of item. */
export const KINDS = Object.freeze(Object.values(Kind));

/** Reports whether k is one of KINDS. */
export function validKind(k) {
  return KINDS.includes(k);
}

/** The estimates an item may have, besides 0 for "not estimated". */
export const POINT_SCALE = Object.freeze([1, 2, 3, 5, 8, 13, 21]);

/** Reports whether p is 0 or on the POINT_SCALE. */
export function validPoints(p) {
  return p === 0 || POINT_SCALE.includes(p);
}

/** An entry of a product's backlog. */
export class Item {
  constructor({
    id = 0,
    productId = 0,
    title = '',
    description = '',
    kind = Kind.STORY,
    status = Status.NEW,
    points = 0,
    rank = 0,
    sprintId = 0,
    assigneeId = 0,
    labels = [],
    blocked = false,
    blockedReason = '',
    createdAt = new Date(0),
    updatedAt = new Date(0),
  } = {}) {
    this.id = id;
    this.productId = productId;
    this.title = title;
    this.description = description;
    this.kind = kind;
    this.status = status;
    this.points = points;
    /** Its place in the product's backlog, 1 for the top; 0 once removed. */
    this.rank = rank;
    /** The sprint it is planned into, 0 for none. */
    this.sprintId = sprintId;
    /** The user it is assigned to, 0 for nobody. */
    this.assigneeId = assigneeId;
    this.labels = [...labels];
    /** Set while something outside the team holds the item up; blockedReason says what. */
    this.blocked = blocked;
    this.blockedReason = blockedReason;
    this.createdAt = createdAt;
    this.updatedAt = updatedAt;
  }

  /** Reports whether the item has points. */
  get estimated() {
    return this.points > 0;
  }

  /** Reports whether the item has a place in the backlog: every item has one but those removed. */
  get ranked() {
    return this.status !== Status.REMOVED;
  }

  /** Reports whether the item carries a label (compared as normalizeLabels writes it). */
  hasLabel(label) {
    return this.labels.includes(normalizeLabel(label));
  }

  /**
   * Checks the fields a user sets. It does not check the status against the workflow, nor the
   * rank or the sprint, which the service keeps.
   */
  validate() {
    requireText('title', this.title, MAX_TITLE_LEN);
    limitText('description', this.description, MAX_DESCRIPTION_LEN);
    if (!validKind(this.kind)) {
      throw invalid('kind', 'must be one of story, bug, chore');
    }
    if (!validStatus(this.status)) {
      throw invalid('status', `unknown status "${this.status}"`);
    }
    if (!validPoints(this.points)) {
      throw invalid('points', 'must be 0 or one of 1, 2, 3, 5, 8, 13, 21');
    }
    if (this.assigneeId < 0) {
      throw invalid('assignee_id', 'must not be negative');
    }
    normalizeLabels(this.labels);
    limitText('blocked_reason', this.blockedReason, MAX_TITLE_LEN);
  }

  clone() {
    return new Item(this);
  }

  toJSON() {
    return {
      id: this.id,
      product_id: this.productId,
      title: this.title,
      description: this.description,
      kind: this.kind,
      status: this.status,
      points: this.points,
      rank: this.rank,
      sprint_id: this.sprintId,
      assignee_id: this.assigneeId,
      labels: this.labels,
      blocked: this.blocked,
      blocked_reason: this.blockedReason,
      created_at: formatTime(this.createdAt),
      updated_at: formatTime(this.updatedAt),
    };
  }

  static fromJSON(o) {
    return new Item({
      id: o.id,
      productId: o.product_id,
      title: o.title,
      description: o.description,
      kind: o.kind,
      status: o.status,
      points: o.points,
      rank: o.rank,
      sprintId: o.sprint_id,
      assigneeId: o.assignee_id,
      labels: o.labels ?? [],
      blocked: o.blocked ?? false,
      blockedReason: o.blocked_reason ?? '',
      createdAt: parseTime(o.created_at),
      updatedAt: parseTime(o.updated_at),
    });
  }
}
