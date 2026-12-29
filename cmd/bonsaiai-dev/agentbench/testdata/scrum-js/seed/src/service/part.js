import { requireAction } from '../auth/roles.js';

/**
 * One part of the service: the rules of one kind of record. Every part shares the service's
 * store and clock, and may call the other parts through it.
 */
export class Part {
  /** @param {import('./service.js').Service} svc */
  constructor(svc) {
    this.svc = svc;
  }

  /** @returns {import('../store/memory.js').MemoryStore} */
  get store() {
    return this.svc.store;
  }

  /** Returns the service's time. */
  now() {
    return this.svc.now();
  }
}

/**
 * Returns if actor may do the action.
 * @throws {import('../auth/roles.js').ForbiddenError}
 */
export function allow(actor, action) {
  requireAction(actor, action);
}
