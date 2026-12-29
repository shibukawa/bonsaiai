import { addDays, daysBetween } from './date.js';
import { invalid } from './errors.js';
import { limitText, requireText, MAX_DESCRIPTION_LEN, MAX_NAME_LEN } from './text.js';

/**
 * Where a sprint is in its life.
 * @enum {string}
 */
export const SprintState = Object.freeze({
  PLANNED: 'planned',
  ACTIVE: 'active',
  CLOSED: 'closed',
});

/** The longest a sprint may last, in days. */
export const MAX_SPRINT_DAYS = 31;

/** A time box in which the team works on a set of a product's items. */
export class Sprint {
  constructor({
    id = 0,
    productId = 0,
    name = '',
    goal = '',
    start = '',
    end = '',
    state = SprintState.PLANNED,
    capacity = 0,
    carriedOver = null,
  } = {}) {
    this.id = id;
    this.productId = productId;
    this.name = name;
    this.goal = goal;
    /** Its first day, YYYY-MM-DD. */
    this.start = start;
    /** Its last day, YYYY-MM-DD. */
    this.end = end;
    this.state = state;
    /** The points the team can take on in it. */
    this.capacity = capacity;
    /**
     * The IDs of the items that went back to the backlog when the sprint closed, in the order
     * they had; null until then.
     * @type {number[] | null}
     */
    this.carriedOver = carriedOver ? [...carriedOver] : null;
  }

  /** Checks the fields a user sets. */
  validate() {
    requireText('name', this.name, MAX_NAME_LEN);
    limitText('goal', this.goal, MAX_DESCRIPTION_LEN);
    if (!this.start) {
      throw invalid('start', 'is required');
    }
    if (!this.end) {
      throw invalid('end', 'is required');
    }
    if (this.end < this.start) {
      throw invalid('end', 'is before the start');
    }
    const n = daysBetween(this.start, this.end) + 1;
    if (n > MAX_SPRINT_DAYS) {
      throw invalid('end', `the sprint lasts ${n} days, at most ${MAX_SPRINT_DAYS} allowed`);
    }
    if (!Number.isInteger(this.capacity) || this.capacity <= 0) {
      throw invalid('capacity', 'must be a positive number of points');
    }
    if (!Object.values(SprintState).includes(this.state)) {
      throw invalid('state', `unknown state "${this.state}"`);
    }
  }

  /** Returns every day of the sprint, from its start to its end. */
  days() {
    if (!this.start || this.end < this.start) {
      return [];
    }
    const days = [];
    for (let d = this.start; d <= this.end; d = addDays(d, 1)) {
      days.push(d);
    }
    return days;
  }

  /** Reports whether items may still be planned into the sprint. */
  get open() {
    return this.state === SprintState.PLANNED || this.state === SprintState.ACTIVE;
  }

  clone() {
    return new Sprint(this);
  }

  toJSON() {
    const json = {
      id: this.id,
      product_id: this.productId,
      name: this.name,
      goal: this.goal,
      start: this.start,
      end: this.end,
      state: this.state,
      capacity: this.capacity,
    };
    if (this.carriedOver) {
      json.carried_over = this.carriedOver;
    }
    return json;
  }

  static fromJSON(o) {
    return new Sprint({
      id: o.id,
      productId: o.product_id,
      name: o.name,
      goal: o.goal,
      start: o.start,
      end: o.end,
      state: o.state,
      capacity: o.capacity,
      carriedOver: o.carried_over ?? null,
    });
  }
}
