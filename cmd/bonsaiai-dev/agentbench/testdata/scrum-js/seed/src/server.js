// The service put together: a store, the rules, the sessions and the HTTP interface.

import http from 'node:http';

import { createApp } from './api/app.js';
import { Sessions } from './auth/sessions.js';
import { SystemClock } from './clock.js';
import { Service } from './service/service.js';
import { MemoryStore } from './store/memory.js';

export { createApp };

/**
 * @typedef {object} ServerOptions
 * @property {import('./store/memory.js').MemoryStore} [store] the records (an empty store by
 *   default)
 * @property {import('./clock.js').Clock} [clock] the time (the system's by default)
 * @property {number} [sessionTTL] how long a session lasts after its last use, in ms
 * @property {import('./api/log.js').Logger} [logger]
 * @property {() => void} [onChange] called after each request that changed something
 */

/**
 * Returns the request handler of a new service, with the service and its sessions.
 * @param {ServerOptions} [options]
 */
export function createHandler({ store = new MemoryStore(), clock = new SystemClock(), sessionTTL, logger, onChange } = {}) {
  const service = new Service(store, clock);
  const sessions = new Sessions(clock, sessionTTL);
  const handler = createApp({ service, sessions, logger, onChange });
  return { handler, service, sessions };
}

/**
 * Returns an http.Server of a new service, not yet listening, with the service and its
 * sessions.
 * @param {ServerOptions} [options]
 */
export function createServer(options = {}) {
  const { handler, service, sessions } = createHandler(options);
  const server = http.createServer((req, res) => {
    handler(req, res).catch((err) => {
      // recoverErrors answers every error; this is for one in writing that answer.
      res.destroy(err);
    });
  });
  return { server, service, sessions };
}
