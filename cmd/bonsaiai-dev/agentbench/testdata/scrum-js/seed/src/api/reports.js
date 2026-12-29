import { writeJSON } from './json.js';
import { pathId, queryInt } from './params.js';

/** GET /api/sprints/:id/burndown. */
export function burndown({ svc }) {
  return ({ res, params, actor }) => writeJSON(res, 200, svc.reports.burndown(actor, pathId(params, 'id')));
}

/** GET /api/sprints/:id/summary. */
export function summary({ svc }) {
  return ({ res, params, actor }) => writeJSON(res, 200, svc.reports.summary(actor, pathId(params, 'id')));
}

/** GET /api/products/:id/velocity?sprints=N. */
export function velocity({ svc }) {
  return ({ res, params, query, actor }) => {
    const id = pathId(params, 'id');
    const n = queryInt(query, 'sprints');
    writeJSON(res, 200, svc.reports.velocity(actor, id, n));
  };
}
