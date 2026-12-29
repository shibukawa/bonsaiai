import * as comments from './comments.js';
import * as items from './items.js';
import * as products from './products.js';
import * as reports from './reports.js';
import * as sprints from './sprints.js';
import * as tasks from './tasks.js';
import * as users from './users.js';

/**
 * Registers the API's handlers. Each is a function of the deps (the service and the sessions)
 * that returns the route's handler.
 * @param {import('./router.js').Router} r
 * @param {{svc: import('../service/service.js').Service, sessions: import('../auth/sessions.js').Sessions}} deps
 */
export function routes(r, deps) {
  r.addPublic('POST', '/api/login', users.login(deps));
  r.add('GET', '/api/me', users.me(deps));

  r.add('GET', '/api/users', users.list(deps));
  r.add('POST', '/api/users', users.create(deps));

  r.add('GET', '/api/products', products.list(deps));
  r.add('POST', '/api/products', products.create(deps));
  r.add('GET', '/api/products/:id', products.get(deps));
  r.add('PATCH', '/api/products/:id', products.update(deps));
  r.add('DELETE', '/api/products/:id', products.remove(deps));

  r.add('GET', '/api/products/:id/items', items.list(deps));
  r.add('GET', '/api/products/:id/items.csv', items.exportCSV(deps));
  r.add('POST', '/api/products/:id/items', items.create(deps));
  r.add('GET', '/api/items/:id', items.get(deps));
  r.add('PATCH', '/api/items/:id', items.update(deps));
  r.add('DELETE', '/api/items/:id', items.remove(deps));
  r.add('POST', '/api/items/:id/move', items.move(deps));
  r.add('POST', '/api/items/:id/status', items.changeStatus(deps));

  r.add('GET', '/api/items/:id/tasks', tasks.list(deps));
  r.add('POST', '/api/items/:id/tasks', tasks.create(deps));
  r.add('PATCH', '/api/tasks/:id', tasks.update(deps));
  r.add('DELETE', '/api/tasks/:id', tasks.remove(deps));

  r.add('GET', '/api/items/:id/comments', comments.list(deps));
  r.add('POST', '/api/items/:id/comments', comments.create(deps));

  r.add('GET', '/api/products/:id/sprints', sprints.list(deps));
  r.add('POST', '/api/products/:id/sprints', sprints.create(deps));
  r.add('GET', '/api/sprints/:id', sprints.get(deps));
  r.add('PATCH', '/api/sprints/:id', sprints.update(deps));
  r.add('POST', '/api/sprints/:id/items', sprints.addItem(deps));
  r.add('DELETE', '/api/sprints/:id/items/:item', sprints.removeItem(deps));
  r.add('POST', '/api/sprints/:id/start', sprints.start(deps));
  r.add('POST', '/api/sprints/:id/close', sprints.close(deps));

  r.add('GET', '/api/sprints/:id/burndown', reports.burndown(deps));
  r.add('GET', '/api/sprints/:id/summary', reports.summary(deps));
  r.add('GET', '/api/products/:id/velocity', reports.velocity(deps));
}
