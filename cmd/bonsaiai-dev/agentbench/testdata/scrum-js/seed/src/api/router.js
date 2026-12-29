/**
 * What a route's handler is given.
 * @typedef {object} Context
 * @property {import('node:http').IncomingMessage} req
 * @property {import('node:http').ServerResponse} res
 * @property {Record<string, string>} params the path's parameters, by name
 * @property {URLSearchParams} query
 * @property {import('../model/user.js').User} [actor] the user logged in, for a route that
 *   needs one
 */

/**
 * @typedef {(ctx: Context) => Promise<void> | void} Handler
 * @typedef {{method: string, parts: string[], handler: Handler, public: boolean}} Route
 */

/**
 * Finds the route of a request by its method and path. A pattern is a path whose segments may
 * be parameters: "/api/items/:id/move".
 */
export class Router {
  constructor() {
    /** @type {Route[]} */
    this.routes = [];
  }

  /**
   * Adds a route whose handler needs the user logged in.
   * @param {string} method
   * @param {string} pattern
   * @param {Handler} handler
   */
  add(method, pattern, handler) {
    this.routes.push({ method, parts: split(pattern), handler, public: false });
  }

  /** Adds a route whose handler needs no login. */
  addPublic(method, pattern, handler) {
    this.routes.push({ method, parts: split(pattern), handler, public: true });
  }

  /**
   * Returns the route of a method and path, with the path's parameters, or null if none has
   * them.
   * @returns {{route: Route, params: Record<string, string>} | null}
   */
  match(method, pathname) {
    const parts = split(pathname);
    for (const route of this.routes) {
      if (route.method !== method || route.parts.length !== parts.length) {
        continue;
      }
      const params = {};
      const ok = route.parts.every((p, i) => {
        if (p.startsWith(':')) {
          params[p.slice(1)] = decodeURIComponent(parts[i]);
          return true;
        }
        return p === parts[i];
      });
      if (ok) {
        return { route, params };
      }
    }
    return null;
  }
}

function split(path) {
  return path.split('/').filter((s) => s !== '');
}
