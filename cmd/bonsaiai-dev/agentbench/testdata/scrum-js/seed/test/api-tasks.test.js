import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { dev, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

describe('tasks', () => {
  it('are added to an item, done and deleted', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const it0 = await ts.item(shop.id, { title: 'Cart', points: 3 });
    const path = `/api/items/${it0.id}/tasks`;

    const r = await ts.as(dev, 'POST', path, { title: 'Handler', remaining: 4 });
    wantStatus(r, 201);
    assert.equal(r.json.item_id, it0.id);
    assert.equal(r.json.remaining, 4);
    assert.equal(r.json.done, false);
    wantStatus(await ts.as(dev, 'POST', path, { title: 'Page', remaining: 2 }), 201);

    const taskPath = `/api/tasks/${r.json.id}`;
    const done = await ts.as(dev, 'PATCH', taskPath, { done: true });
    wantStatus(done, 200);
    assert.equal(done.json.done, true);
    assert.equal(done.json.remaining, 0);
    wantError(await ts.as(dev, 'PATCH', taskPath, { remaining: 3 }), 422, 'invalid');

    const list = await ts.as(viewer, 'GET', path);
    wantStatus(list, 200);
    assert.equal(list.json.tasks.length, 2);

    wantStatus(await ts.as(dev, 'DELETE', taskPath), 204);
    wantError(await ts.as(dev, 'DELETE', taskPath), 404, 'not_found');
    wantError(await ts.as(dev, 'POST', path, { title: '', remaining: 1 }), 422, 'invalid');
    wantError(await ts.as(dev, 'POST', path, { title: 'x', remaining: -1 }), 422, 'invalid');
    wantError(await ts.as(viewer, 'POST', path, { title: 'x' }), 403, 'forbidden');
    wantError(await ts.as(viewer, 'GET', '/api/items/999/tasks'), 404, 'not_found');
  });

  it('cannot be added to a removed item', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const it0 = await ts.item(shop.id, { title: 'Cart' });
    wantStatus(await ts.as(owner, 'DELETE', `/api/items/${it0.id}`), 204);
    wantError(await ts.as(dev, 'POST', `/api/items/${it0.id}/tasks`, { title: 'x' }), 409, 'conflict');
  });
});
