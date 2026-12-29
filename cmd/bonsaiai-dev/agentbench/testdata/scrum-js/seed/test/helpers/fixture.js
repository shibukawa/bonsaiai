// A service with a team of four and a clock the test sets, for the tests of the rules without
// HTTP.

import assert from 'node:assert/strict';

import { FakeClock } from '../../src/clock.js';
import { addDays, dateOf } from '../../src/model/date.js';
import { ValidationError } from '../../src/model/errors.js';
import { ConflictError } from '../../src/service/errors.js';
import { Service } from '../../src/service/service.js';
import { MemoryStore } from '../../src/store/memory.js';

export const START = new Date('2025-03-03T09:00:00Z');

export class Fixture {
  constructor() {
    this.clock = new FakeClock(START);
    this.store = new MemoryStore();
    this.svc = new Service(this.store, this.clock);
    this.owner = this.svc.users.ensureOwner('Olivia Owner', 'olivia@example.com').user;
    this.master = this.svc.users.create(this.owner, { name: 'Sam Master', email: 'sam@example.com', role: 'scrum_master' });
    this.dev = this.svc.users.create(this.owner, { name: 'Dana Dev', email: 'dana@example.com', role: 'developer' });
    this.viewer = this.svc.users.create(this.owner, { name: 'Vic Viewer', email: 'vic@example.com', role: 'viewer' });
  }

  product(name = 'Shop') {
    return this.svc.products.create(this.owner, { name });
  }

  item(productId, title, fields = {}) {
    return this.svc.items.create(this.owner, productId, { title, ...fields });
  }

  /** Creates an estimated story and makes it ready. */
  readyItem(productId, title, points) {
    const it = this.item(productId, title, { points });
    return this.svc.workflow.change(this.dev, it.id, 'ready');
  }

  /** Creates a sprint of ten days from today. */
  sprint(productId, name, capacity) {
    const start = dateOf(this.clock.now());
    return this.svc.sprints.create(this.master, productId, { name, start, end: addDays(start, 9), capacity });
  }

  plan(sprintId, itemId) {
    return this.svc.planning.add(this.master, sprintId, itemId);
  }

  status(itemId, to) {
    return this.svc.workflow.change(this.dev, itemId, to);
  }

  /** Returns the titles of a product's backlog, in rank order. */
  titles(productId) {
    return this.svc.ranking.ranked(productId).map((it) => it.title);
  }
}

/** Asserts that fn throws a ConflictError. */
export function throwsConflict(fn) {
  assert.throws(fn, ConflictError);
}

/** Asserts that fn throws a ValidationError of the field. */
export function throwsInvalid(fn, field) {
  assert.throws(fn, (err) => err instanceof ValidationError && err.field === field);
}
