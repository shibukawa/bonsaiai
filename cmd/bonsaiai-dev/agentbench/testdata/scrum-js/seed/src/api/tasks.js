import { decode, noContent, writeJSON } from './json.js';
import { pathId } from './params.js';

/** GET /api/items/:id/tasks. */
export function list({ svc }) {
  return ({ res, params, actor }) => writeJSON(res, 200, { tasks: svc.tasks.list(actor, pathId(params, 'id')) });
}

/** POST /api/items/:id/tasks {"title", "remaining"}. */
export function create({ svc }) {
  return async ({ req, res, params, actor }) => {
    const itemId = pathId(params, 'id');
    const body = await decode(req, { title: 'string', remaining: 'int' });
    writeJSON(res, 201, svc.tasks.create(actor, itemId, { title: body.title ?? '', remaining: body.remaining ?? 0 }));
  };
}

/** PATCH /api/tasks/:id {"title", "done", "remaining"}. */
export function update({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, { title: 'string', done: 'bool', remaining: 'int' });
    writeJSON(res, 200, svc.tasks.update(actor, id, { title: body.title, done: body.done, remaining: body.remaining }));
  };
}

/** DELETE /api/tasks/:id. */
export function remove({ svc }) {
  return ({ res, params, actor }) => {
    svc.tasks.delete(actor, pathId(params, 'id'));
    noContent(res);
  };
}
