import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { dev, master, newTestServer, viewer, wantError, wantStatus } from './helpers/server.js';

describe('sprints', () => {
  it('are created planned, with their dates checked', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const path = `/api/products/${shop.id}/sprints`;
    const r = await ts.as(master, 'POST', path, {
      name: 'Sprint 1',
      goal: 'Checkout',
      start: '2025-03-03',
      end: '2025-03-14',
      capacity: 21,
    });
    wantStatus(r, 201);
    const sp = r.json;
    assert.equal(sp.state, 'planned');
    assert.equal(sp.start, '2025-03-03');
    assert.equal(sp.end, '2025-03-14');

    const cases = [
      [{ name: 'S', start: '03/03/2025', end: '2025-03-14', capacity: 5 }, 'start'],
      [{ name: 'S', start: '2025-02-30', end: '2025-03-14', capacity: 5 }, 'start'],
      [{ name: 'S', start: '2025-03-03', capacity: 5 }, 'end'],
      [{ name: 'S', start: '2025-03-03', end: '2025-03-01', capacity: 5 }, 'end'],
      [{ name: 'S', start: '2025-03-01', end: '2025-04-30', capacity: 5 }, 'end'],
      [{ name: 'S', start: '2025-03-03', end: '2025-03-14' }, 'capacity'],
      [{ start: '2025-03-03', end: '2025-03-14', capacity: 5 }, 'name'],
    ];
    for (const [body, field] of cases) {
      const e = wantError(await ts.as(master, 'POST', path, body), 422, 'invalid');
      assert.equal(e.field, field, JSON.stringify(body));
    }
    wantError(await ts.as(dev, 'POST', path, { name: 'S' }), 403, 'forbidden');

    const list = await ts.as(viewer, 'GET', path);
    wantStatus(list, 200);
    assert.deepEqual(list.json.sprints.map((s) => s.id), [sp.id]);
  });

  it('are planned within their capacity', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 8);
    const a = await ts.readyItem(shop.id, 'A', 5);
    const b = await ts.readyItem(shop.id, 'B', 3);
    const c = await ts.readyItem(shop.id, 'C', 1);
    const fresh = await ts.item(shop.id, { title: 'New', points: 2 });
    await ts.plan(sp.id, b.id);
    await ts.plan(sp.id, a.id);

    const items = `/api/sprints/${sp.id}/items`;
    wantError(await ts.as(master, 'POST', items, { item_id: c.id }), 409, 'conflict');
    wantError(await ts.as(master, 'POST', items, { item_id: fresh.id }), 409, 'conflict');
    wantError(await ts.as(master, 'POST', items, { item_id: a.id }), 409, 'conflict');
    wantError(await ts.as(master, 'POST', items, {}), 422, 'invalid');
    wantError(await ts.as(master, 'POST', items, { item_id: 999 }), 404, 'not_found');
    wantError(await ts.as(dev, 'POST', items, { item_id: c.id }), 403, 'forbidden');

    const r = await ts.as(viewer, 'GET', `/api/sprints/${sp.id}`);
    wantStatus(r, 200);
    assert.equal(r.json.name, 'S1');
    assert.equal(r.json.committed, 8);
    assert.deepEqual(r.json.items.map((it) => it.id), [a.id, b.id]);

    wantStatus(await ts.as(master, 'DELETE', `${items}/${b.id}`), 204);
    wantError(await ts.as(master, 'DELETE', `${items}/${b.id}`), 409, 'conflict');
    await ts.plan(sp.id, c.id);
  });

  it('change until they are closed, never below what is planned', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 10);
    await ts.plan(sp.id, (await ts.readyItem(shop.id, 'A', 8)).id);
    const path = `/api/sprints/${sp.id}`;

    const r = await ts.as(master, 'PATCH', path, { goal: 'Pay', end: '2025-03-07' });
    wantStatus(r, 200);
    assert.equal(r.json.goal, 'Pay');
    assert.equal(r.json.end, '2025-03-07');
    assert.equal(r.json.capacity, 10);
    wantError(await ts.as(master, 'PATCH', path, { capacity: 5 }), 409, 'conflict');
    wantError(await ts.as(master, 'PATCH', path, { start: 'soon' }), 422, 'invalid');
    wantError(await ts.as(dev, 'PATCH', path, { goal: 'x' }), 403, 'forbidden');

    await ts.sprintAction(sp.id, 'start');
    await ts.sprintAction(sp.id, 'close');
    wantError(await ts.as(master, 'PATCH', path, { goal: 'Later' }), 409, 'conflict');
  });

  it('start one at a time and send what is left back to the top', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 20);
    const next = await ts.sprint(shop.id, 'S2', 20);
    const top = await ts.item(shop.id, { title: 'Top' });
    const done = await ts.readyItem(shop.id, 'Done', 5);
    const left = await ts.readyItem(shop.id, 'Left', 3);
    await ts.plan(sp.id, done.id);
    await ts.plan(sp.id, left.id);

    assert.equal((await ts.sprintAction(sp.id, 'start')).state, 'active');
    wantError(await ts.as(master, 'POST', `/api/sprints/${next.id}/start`), 409, 'conflict');
    wantError(await ts.as(master, 'POST', `/api/sprints/${next.id}/close`), 409, 'conflict');
    wantError(await ts.as(dev, 'POST', `/api/sprints/${sp.id}/close`), 403, 'forbidden');

    await ts.setStatus(done.id, 'in_progress');
    await ts.setStatus(done.id, 'done');
    await ts.setStatus(left.id, 'in_progress');

    const closed = await ts.sprintAction(sp.id, 'close');
    assert.equal(closed.state, 'closed');
    assert.deepEqual(closed.items.map((it) => it.id), [done.id]);
    const back = (await ts.as(viewer, 'GET', `/api/items/${left.id}`)).json;
    assert.equal(back.status, 'ready');
    assert.equal(back.sprint_id, 0);
    assert.equal(back.rank, 1);
    assert.deepEqual(await ts.backlog(shop.id), [left.id, top.id, done.id]);
    wantError(await ts.as(master, 'POST', `/api/sprints/${sp.id}/start`), 409, 'conflict');
    await ts.sprintAction(next.id, 'start');
  });
});
