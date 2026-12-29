import { decode, noContent, writeJSON } from './json.js';
import { pathId } from './params.js';

const productFields = { name: 'string', description: 'string', wip_limit: 'int' };

/** GET /api/products. */
export function list({ svc }) {
  return ({ res, actor }) => writeJSON(res, 200, { products: svc.products.list(actor) });
}

/** POST /api/products {"name", "description"}. */
export function create({ svc }) {
  return async ({ req, res, actor }) => {
    const body = await decode(req, productFields);
    const p = svc.products.create(actor, {
      name: body.name ?? '',
      description: body.description ?? '',
      wipLimit: body.wip_limit ?? 0,
    });
    writeJSON(res, 201, p);
  };
}

/** GET /api/products/:id. */
export function get({ svc }) {
  return ({ res, params, actor }) => writeJSON(res, 200, svc.products.get(actor, pathId(params, 'id')));
}

/** PATCH /api/products/:id: the fields given change. */
export function update({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, productFields);
    const p = svc.products.update(actor, id, { name: body.name, description: body.description, wipLimit: body.wip_limit });
    writeJSON(res, 200, p);
  };
}

/** DELETE /api/products/:id. */
export function remove({ svc }) {
  return ({ res, params, actor }) => {
    svc.products.delete(actor, pathId(params, 'id'));
    noContent(res);
  };
}
