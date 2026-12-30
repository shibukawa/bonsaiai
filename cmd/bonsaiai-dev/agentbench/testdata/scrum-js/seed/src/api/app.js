// The service's HTTP interface: JSON in and out under /api, and the page at /.
//
// A client logs in with POST /api/login and sends the token it gets back as
// "Authorization: Bearer TOKEN". Errors come as {"error": {"code": ..., "message": ...}}.

import { bearerToken } from '../auth/token.js';
import { describe, notFound, unauthorized } from './errors.js';
import { writeJSON } from './json.js';
import { discardLogger } from './log.js';
import { logRequests, notifyChanges, recoverErrors } from './middleware.js';
import { Router } from './router.js';
import { routes } from './routes.js';
import { serveStatic } from './static.js';

/**
 * @typedef {object} AppConfig
 * @property {import('../service/service.js').Service} service
 * @property {import('../auth/sessions.js').Sessions} sessions
 * @property {import('./log.js').Logger} [logger] logs each request and each internal error;
 *   none discards them
 * @property {() => void} [onChange] called after each API request that may have changed
 *   something (any method but GET and HEAD) and succeeded
 */

/**
 * Returns the request handler of the API and the page, for node:http.
 * @param {AppConfig} config
 * @returns {import('./middleware.js').RequestHandler}
 */
export function createApp({ service, sessions, logger = discardLogger, onChange }) {
  const router = new Router();
  routes(router, { svc: service, sessions });

  /** Returns the user of a request's bearer token. */
  const authenticate = (req) => {
    const token = bearerToken(req.headers.authorization);
    const id = token ? sessions.lookup(token) : null;
    if (id === null) {
      throw unauthorized();
    }
    try {
      return service.users.byId(id);
    } catch {
      sessions.revoke(token); // the user is gone since the session began
      throw unauthorized();
    }
  };

  const dispatch = async (req, res) => {
    const url = new URL(req.url ?? '/', 'http://localhost');
    const found = router.match(req.method, url.pathname);
    if (!found && !url.pathname.startsWith('/api/')) {
      serveStatic(req, res, url.pathname);
      return;
    }
    try {
      if (!found) {
        throw notFound();
      }
      const { route, params } = found;
      const ctx = { req, res, params, query: url.searchParams };
      if (!route.public) {
        ctx.actor = authenticate(req);
      }
      await route.handler(ctx);
    } catch (err) {
      const [status, body] = describe(err);
      if (status === 500) {
        logger.error('request failed', { method: req.method, path: url.pathname, err: err?.stack ?? String(err) });
      }
      writeJSON(res, status, body);
    }
  };

  return recoverErrors(logger, logRequests(logger, notifyChanges(onChange, dispatch)));
}
