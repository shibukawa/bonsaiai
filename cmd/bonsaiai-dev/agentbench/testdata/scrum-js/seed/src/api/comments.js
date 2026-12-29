import { decode, writeJSON } from './json.js';
import { pathId } from './params.js';

/** GET /api/items/:id/comments. */
export function list({ svc }) {
  return ({ res, params, actor }) => {
    writeJSON(res, 200, { comments: svc.comments.list(actor, pathId(params, 'id')) });
  };
}

/** POST /api/items/:id/comments {"body": "..."}. */
export function create({ svc }) {
  return async ({ req, res, params, actor }) => {
    const itemId = pathId(params, 'id');
    const body = await decode(req, { body: 'string' });
    writeJSON(res, 201, svc.comments.add(actor, itemId, body.body ?? ''));
  };
}
