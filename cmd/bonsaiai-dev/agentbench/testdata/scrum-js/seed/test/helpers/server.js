// An in-process server for the tests of the HTTP API: a service with a team of four, each
// logged in, on a port of its own, and a clock the test sets.

import assert from 'node:assert/strict';

import { DAY, FakeClock } from '../../src/clock.js';
import { addDays, dateOf } from '../../src/model/date.js';
import { Role } from '../../src/model/role.js';
import { createServer } from '../../src/server.js';

/** The time every test server starts at. */
export const START = new Date('2025-03-03T09:00:00Z');

/** Outlasts the weeks some tests let pass between requests. */
export const SESSION_TTL = 365 * DAY;

export const owner = Role.PRODUCT_OWNER;
export const master = Role.SCRUM_MASTER;
export const dev = Role.DEVELOPER;
export const viewer = Role.VIEWER;

/**
 * A response, read whole.
 * @typedef {object} Reply
 * @property {number} status
 * @property {Headers} headers
 * @property {string} text the body
 * @property {any} json the body read as JSON (undefined if it is not JSON)
 */

export class TestServer {
  constructor() {
    this.clock = new FakeClock(START);
    /** @type {Record<string, import('../../src/model/user.js').User>} */
    this.users = {};
    /** @type {Record<string, string>} */
    this.tokens = {};
    /** The calls of onChange. */
    this.changes = 0;
    const { server, service } = createServer({
      clock: this.clock,
      sessionTTL: SESSION_TTL,
      onChange: () => this.changes++,
    });
    this.server = server;
    this.service = service;
  }

  /** Starts listening and logs the team in. */
  async start() {
    await new Promise((resolve) => this.server.listen(0, '127.0.0.1', resolve));
    this.base = `http://127.0.0.1:${this.server.address().port}`;
    const svc = this.service;
    const { user: first } = svc.users.ensureOwner('Olivia Owner', 'olivia@example.com');
    this.users[owner] = first;
    for (const u of [
      { name: 'Sam Master', email: 'sam@example.com', role: master },
      { name: 'Dana Dev', email: 'dana@example.com', role: dev },
      { name: 'Vic Viewer', email: 'vic@example.com', role: viewer },
    ]) {
      this.users[u.role] = svc.users.create(first, u);
    }
    for (const [role, u] of Object.entries(this.users)) {
      const r = await this.do('', 'POST', '/api/login', { email: u.email });
      wantStatus(r, 200);
      this.tokens[role] = r.json.token;
    }
    this.changes = 0;
  }

  async close() {
    this.server.closeAllConnections();
    await new Promise((resolve) => this.server.close(resolve));
  }

  /**
   * Sends a request with a token ("" for none) and a body (undefined for none; a string is
   * sent as it is, anything else as JSON).
   * @returns {Promise<Reply>}
   */
  async do(token, method, path, body) {
    const headers = {};
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    let payload;
    if (typeof body === 'string') {
      payload = body;
    } else if (body !== undefined && body !== null) {
      payload = JSON.stringify(body);
      headers['Content-Type'] = 'application/json';
    }
    const res = await fetch(this.base + path, { method, headers, body: payload });
    const text = await res.text();
    let json;
    try {
      json = JSON.parse(text);
    } catch {
      json = undefined;
    }
    return { status: res.status, headers: res.headers, text, json };
  }

  /** Sends a request as the user with the role. */
  as(role, method, path, body) {
    return this.do(this.tokens[role], method, path, body);
  }

  /** Creates a product and returns it. */
  async product(name) {
    const r = await this.as(owner, 'POST', '/api/products', { name });
    wantStatus(r, 201);
    return r.json;
  }

  /** Creates an item in a product and returns it. */
  async item(productId, fields) {
    const r = await this.as(owner, 'POST', `/api/products/${productId}/items`, fields);
    wantStatus(r, 201);
    return r.json;
  }

  /** Creates an estimated story and makes it ready. */
  async readyItem(productId, title, points) {
    const it = await this.item(productId, { title, points });
    return this.setStatus(it.id, 'ready');
  }

  /** Changes an item's status as a developer. */
  async setStatus(id, status) {
    const r = await this.as(dev, 'POST', `/api/items/${id}/status`, { status });
    wantStatus(r, 200);
    return r.json;
  }

  /** Creates a sprint of ten days from today. */
  async sprint(productId, name, capacity) {
    const today = dateOf(this.clock.now());
    const r = await this.as(master, 'POST', `/api/products/${productId}/sprints`, {
      name,
      start: today,
      end: addDays(today, 9),
      capacity,
    });
    wantStatus(r, 201);
    return r.json;
  }

  /** Puts an item into a sprint. */
  async plan(sprintId, itemId) {
    wantStatus(await this.as(master, 'POST', `/api/sprints/${sprintId}/items`, { item_id: itemId }), 200);
  }

  /** Starts or closes a sprint, and returns the sprint with its items. */
  async sprintAction(sprintId, action) {
    const r = await this.as(master, 'POST', `/api/sprints/${sprintId}/${action}`);
    wantStatus(r, 200);
    return r.json;
  }

  /** Returns the IDs of a product's backlog, in the order listed. */
  async backlog(productId) {
    const r = await this.as(viewer, 'GET', `/api/products/${productId}/items`);
    wantStatus(r, 200);
    return r.json.items.map((it) => it.id);
  }
}

/**
 * Returns a started test server, which closes when the test ends.
 * @param {import('node:test').TestContext} t
 */
export async function newTestServer(t) {
  const ts = new TestServer();
  await ts.start();
  t.after(() => ts.close());
  return ts;
}

/** Checks the status of a reply. */
export function wantStatus(r, status) {
  assert.equal(r.status, status, `status ${r.status}, want ${status}; body ${r.text}`);
}

/** Checks a reply is an error with the status and code, and returns its error. */
export function wantError(r, status, code) {
  wantStatus(r, status);
  const e = r.json?.error;
  assert.ok(e, `no error in ${r.text}`);
  assert.equal(e.code, code, `error ${r.text}, want code ${code}`);
  assert.ok(e.message, `error ${r.text} has no message`);
  return e;
}

/** One day, for the clock. */
export { DAY };
