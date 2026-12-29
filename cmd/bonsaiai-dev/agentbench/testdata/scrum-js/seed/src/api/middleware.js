// Wrappers around a request handler, (req, res) => Promise<void>, that the app is made of.

import { Code } from './errors.js';
import { writeJSON } from './json.js';

/**
 * @typedef {(req: import('node:http').IncomingMessage, res: import('node:http').ServerResponse) => Promise<void>} RequestHandler
 */

/**
 * Logs each request with its status and how long it took.
 * @param {import('./log.js').Logger} log
 * @param {RequestHandler} next
 * @returns {RequestHandler}
 */
export function logRequests(log, next) {
  return async (req, res) => {
    const began = performance.now();
    try {
      await next(req, res);
    } finally {
      const path = new URL(req.url ?? '/', 'http://localhost').pathname;
      log.info('request', {
        method: req.method,
        path,
        status: res.statusCode,
        duration: `${(performance.now() - began).toFixed(1)}ms`,
      });
    }
  };
}

/**
 * Turns an error a handler did not answer itself into a 500 response, and logs it.
 * @param {import('./log.js').Logger} log
 * @param {RequestHandler} next
 * @returns {RequestHandler}
 */
export function recoverErrors(log, next) {
  return async (req, res) => {
    try {
      await next(req, res);
    } catch (err) {
      log.error('unhandled error', { method: req.method, path: req.url, err: err?.stack ?? String(err) });
      if (!res.headersSent) {
        writeJSON(res, 500, { error: { code: Code.INTERNAL, message: 'internal error' } });
      } else {
        res.destroy();
      }
    }
  };
}

/**
 * Calls onChange after each API request that succeeded and may have changed something: any
 * method but GET and HEAD, under /api/, but logging in.
 * @param {(() => void) | undefined} onChange
 * @param {RequestHandler} next
 * @returns {RequestHandler}
 */
export function notifyChanges(onChange, next) {
  if (!onChange) {
    return next;
  }
  return async (req, res) => {
    await next(req, res);
    const path = new URL(req.url ?? '/', 'http://localhost').pathname;
    if (req.method !== 'GET' && req.method !== 'HEAD' && path.startsWith('/api/') && path !== '/api/login' &&
      res.statusCode < 400) {
      onChange();
    }
  };
}
