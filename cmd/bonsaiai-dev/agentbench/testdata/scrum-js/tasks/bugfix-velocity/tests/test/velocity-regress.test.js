import assert from 'node:assert/strict';
import { test } from 'node:test';

import { DAY, newTestServer, viewer, wantStatus } from './helpers/server.js';

test('the velocity of a new team', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const velocity = async (query) => {
    const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/velocity${query}`);
    wantStatus(r, 200);
    return r.json;
  };
  const none = await velocity('');
  assert.equal(none.velocity, 0);
  assert.equal(none.sprints.length, 0);

  const runSprint = async (name, points) => {
    const sp = await ts.sprint(shop.id, name, 20);
    const it = await ts.readyItem(shop.id, 'story', points);
    await ts.plan(sp.id, it.id);
    await ts.sprintAction(sp.id, 'start');
    await ts.setStatus(it.id, 'in_progress');
    await ts.setStatus(it.id, 'done');
    await ts.sprintAction(sp.id, 'close');
    ts.clock.advance(14 * DAY);
  };
  await runSprint('Sprint 1', 8);
  await runSprint('Sprint 2', 5);
  // An active sprint does not count.
  const active = await ts.sprint(shop.id, 'Sprint 3', 20);
  const it = await ts.readyItem(shop.id, 'story', 13);
  await ts.plan(active.id, it.id);
  await ts.sprintAction(active.id, 'start');

  const cases = [
    ['', 6.5, 2],
    ['?sprints=2', 6.5, 2],
    ['?sprints=3', 6.5, 2],
    ['?sprints=5', 6.5, 2],
    ['?sprints=1', 5, 1],
  ];
  for (const [query, mean, sprints] of cases) {
    await t.test(`window${query}`, async () => {
      const v = await velocity(query);
      assert.equal(v.velocity, mean);
      assert.equal(v.sprints.length, sprints);
    });
  }
});
