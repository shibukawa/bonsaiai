import { invalid } from '../model/errors.js';
import { requireDate } from '../model/date.js';
import { committedPoints } from '../report/points.js';
import { decode, noContent, writeJSON } from './json.js';
import { pathId } from './params.js';

const sprintFields = { name: 'string', goal: 'string', start: 'string', end: 'string', capacity: 'int' };

/** Returns the sprint fields of a request body, its dates read. */
function sprintInput(body) {
  return {
    name: body.name,
    goal: body.goal,
    start: body.start === undefined ? undefined : requireDate('start', body.start),
    end: body.end === undefined ? undefined : requireDate('end', body.end),
    capacity: body.capacity,
  };
}

/** Writes a sprint with the items planned into it and their points. */
function writeSprint(svc, res, actor, sp) {
  const items = svc.planning.items(actor, sp.id);
  writeJSON(res, 200, { ...sp.toJSON(), committed: committedPoints(items, sp.id), items });
}

/** GET /api/products/:id/sprints. */
export function list({ svc }) {
  return ({ res, params, actor }) => {
    writeJSON(res, 200, { sprints: svc.sprints.list(actor, pathId(params, 'id')) });
  };
}

/** POST /api/products/:id/sprints {"name", "goal", "start", "end", "capacity"}. */
export function create({ svc }) {
  return async ({ req, res, params, actor }) => {
    const productId = pathId(params, 'id');
    const body = await decode(req, sprintFields);
    writeJSON(res, 201, svc.sprints.create(actor, productId, sprintInput(body)));
  };
}

/** GET /api/sprints/:id: the sprint and its items. */
export function get({ svc }) {
  return ({ res, params, actor }) => writeSprint(svc, res, actor, svc.sprints.get(actor, pathId(params, 'id')));
}

/** PATCH /api/sprints/:id: the fields given change. */
export function update({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, sprintFields);
    writeSprint(svc, res, actor, svc.sprints.update(actor, id, sprintInput(body)));
  };
}

/** POST /api/sprints/:id/items {"item_id": N}. */
export function addItem({ svc }) {
  return async ({ req, res, params, actor }) => {
    const id = pathId(params, 'id');
    const body = await decode(req, { item_id: 'int' });
    if (!(body.item_id > 0)) {
      throw invalid('item_id', 'is required');
    }
    writeJSON(res, 200, svc.planning.add(actor, id, body.item_id));
  };
}

/** DELETE /api/sprints/:id/items/:item. */
export function removeItem({ svc }) {
  return ({ res, params, actor }) => {
    svc.planning.remove(actor, pathId(params, 'id'), pathId(params, 'item'));
    noContent(res);
  };
}

/** POST /api/sprints/:id/start. */
export function start({ svc }) {
  return ({ res, params, actor }) => writeSprint(svc, res, actor, svc.sprints.start(actor, pathId(params, 'id')));
}

/** POST /api/sprints/:id/close. */
export function close({ svc }) {
  return ({ res, params, actor }) => writeSprint(svc, res, actor, svc.sprints.close(actor, pathId(params, 'id')));
}
