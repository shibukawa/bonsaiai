import { invalid } from '../model/errors.js';
import { decode, noContent, writeJSON } from './json.js';
import { pathId, queryInt } from './params.js';

/** The fields of an item a user writes, in its JSON. */
const itemFields = {
  title: 'string',
  description: 'string',
  kind: 'string',
  points: 'int',
  labels: 'string[]',
  assignee_id: 'int',
};

/** The fields a change to an item may have besides: whether it is blocked, and why. */
const patchFields = { ...itemFields, blocked: 'bool', blocked_reason: 'string' };

/** Returns the item fields of a request body, by their names in the service. */
function itemInput(body) {
  return {
    title: body.title,
    description: body.description,
    kind: body.kind,
    points: body.points,
    labels: body.labels,
    assigneeId: body.assignee_id,
    blocked: body.blocked,
    blockedReason: body.blocked_reason,
  };
}

/**
 * Reads the query parameters of a list of items.
 * @param {URLSearchParams} query
 * @returns {import('../service/query.js').ItemQuery}
 */
export function itemQuery(query) {
  const blocked = query.get('blocked') ?? '';
  if (blocked !== '' && blocked !== 'true' && blocked !== 'false') {
    throw invalid('blocked', `must be true or false, not "${blocked}"`);
  }
  return {
    blocked: blocked === '' ? undefined : blocked === 'true',
    status: query.get('status') ?? '',
    label: query.get('label') ?? '',
    q: query.get('q') ?? '',
    limit: queryInt(query, 'limit'),
    offset: queryInt(query, 'offset'),
  };
}

/** GET /api/products/:id/items?status=&label=&q=&limit=&offset=. */
export function list({ svc }) {
  return ({ res, params, query, actor }) => {
    const productId = pathId(params, 'id');
    const page = svc.backlog.list(actor, productId, itemQuery(query));
    writeJSON(res, 200, { items: page.items, total: page.total, limit: page.limit, offset: page.offset });
  };
}

/** POST /api/products/:id/items. */
export function create({ svc }) {
  return async ({ req, res, params, actor }) => {
    const productId = pathId(params, 'id');
    const body = await decode(req, itemFields);
    writeJSON(res, 201, svc.items.create(actor, productId, itemInput(body)));
  };
}

/** GET /api/items/:id. */
export function get({ svc }) {
  return ({ res, params, actor }) => writeJSON(res, 200, svc.items.get(actor, pathId(params, 'id')));
}

/** PATCH /api/items/:id: the fields given change. */
export function update({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, patchFields);
    writeJSON(res, 200, svc.items.update(actor, id, itemInput(body)));
  };
}

/** DELETE /api/items/:id: the item is removed from its backlog. */
export function remove({ svc }) {
  return ({ res, params, actor }) => {
    svc.items.delete(actor, pathId(params, 'id'));
    noContent(res);
  };
}

/** POST /api/items/:id/move {"rank": N}. */
export function move({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, { rank: 'int' });
    writeJSON(res, 200, svc.ranking.move(actor, id, body.rank ?? 0));
  };
}

/** POST /api/items/:id/status {"status": "..."}. */
export function changeStatus({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, { status: 'string' });
    if (!body.status) {
      throw invalid('status', 'is required');
    }
    writeJSON(res, 200, svc.workflow.change(actor, id, body.status));
  };
}
