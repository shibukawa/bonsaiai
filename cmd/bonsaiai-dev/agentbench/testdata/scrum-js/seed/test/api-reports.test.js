import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { DAY, newTestServer, viewer, wantError, wantStatus } from './helpers/server.js';

describe('sprint reports', () => {
  it('burn down by day and sum up the sprint', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 20);
    const a = await ts.readyItem(shop.id, 'A', 8);
    const b = await ts.readyItem(shop.id, 'B', 5);
    await ts.plan(sp.id, a.id);
    await ts.plan(sp.id, b.id);
    await ts.sprintAction(sp.id, 'start');
    await ts.setStatus(a.id, 'in_progress');
    ts.clock.advance(DAY);
    await ts.setStatus(a.id, 'done');
    ts.clock.advance(DAY);

    const r = await ts.as(viewer, 'GET', `/api/sprints/${sp.id}/burndown`);
    wantStatus(r, 200);
    const bd = r.json;
    assert.equal(bd.total, 13);
    assert.equal(bd.days.length, 10);
    assert.deepEqual(bd.days.slice(0, 4).map((d) => d.remaining), [13, 5, 5, null]);
    assert.equal(bd.days[0].ideal, 13);
    assert.equal(bd.days[9].ideal, 0);

    const s = await ts.as(viewer, 'GET', `/api/sprints/${sp.id}/summary`);
    wantStatus(s, 200);
    assert.equal(s.json.committed, 13);
    assert.equal(s.json.completed, 8);
    assert.equal(s.json.items_done, 1);
    assert.equal(s.json.items_total, 2);
    assert.equal(s.json.percent, 61);
    assert.deepEqual(s.json.items.map((it) => it.id), [a.id, b.id]);
    wantError(await ts.as(viewer, 'GET', '/api/sprints/999/summary'), 404, 'not_found');
    wantError(await ts.as(viewer, 'GET', '/api/sprints/999/burndown'), 404, 'not_found');
  });
});

describe('velocity', () => {
  it('is the mean of the last closed sprints', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    for (const [i, points] of [13, 5, 8].entries()) {
      const sp = await ts.sprint(shop.id, `Sprint ${i + 1}`, 20);
      const it = await ts.readyItem(shop.id, 'story', points);
      await ts.plan(sp.id, it.id);
      await ts.sprintAction(sp.id, 'start');
      await ts.setStatus(it.id, 'in_progress');
      await ts.setStatus(it.id, 'done');
      await ts.sprintAction(sp.id, 'close');
      ts.clock.advance(14 * DAY);
    }

    const cases = [
      ['', 8.67, 3],
      ['?sprints=3', 8.67, 3],
      ['?sprints=2', 6.5, 2],
      ['?sprints=1', 8, 1],
    ];
    for (const [query, mean, sprints] of cases) {
      const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/velocity${query}`);
      wantStatus(r, 200);
      assert.equal(r.json.velocity, mean, query);
      assert.equal(r.json.sprints.length, sprints, query);
    }
    const latest = (await ts.as(viewer, 'GET', `/api/products/${shop.id}/velocity?sprints=1`)).json.sprints[0];
    assert.equal(latest.name, 'Sprint 3');
    assert.equal(latest.points, 8);
    for (const q of ['?sprints=x', '?sprints=-2', '?sprints=100']) {
      wantError(await ts.as(viewer, 'GET', `/api/products/${shop.id}/velocity${q}`), 422, 'invalid');
    }
    wantError(await ts.as(viewer, 'GET', '/api/products/999/velocity'), 404, 'not_found');
  });
});
