import assert from 'node:assert/strict';
import { test } from 'node:test';

import { DAY, newTestServer, viewer, wantStatus } from './helpers/server.js';

test('the burndown after reopening an item', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const sp = await ts.sprint(shop.id, 'S1', 20);
  const a = await ts.readyItem(shop.id, 'A', 8);
  const b = await ts.readyItem(shop.id, 'B', 5);
  await ts.plan(sp.id, a.id);
  await ts.plan(sp.id, b.id);
  await ts.sprintAction(sp.id, 'start');

  await ts.setStatus(a.id, 'in_progress'); // day 1
  await ts.setStatus(a.id, 'done');
  ts.clock.advance(DAY);
  await ts.setStatus(a.id, 'in_progress'); // day 2: reopened
  ts.clock.advance(DAY);
  await ts.setStatus(b.id, 'in_progress'); // day 3
  await ts.setStatus(b.id, 'done');
  ts.clock.advance(DAY);
  await ts.setStatus(a.id, 'done'); // day 4: done again
  ts.clock.advance(DAY);
  await ts.setStatus(a.id, 'in_progress'); // day 5: reopened once more

  const r = await ts.as(viewer, 'GET', `/api/sprints/${sp.id}/burndown`);
  wantStatus(r, 200);
  for (const [i, want] of [5, 13, 8, 0, 8].entries()) {
    await t.test(`day ${i + 1}`, () => {
      assert.equal(r.json.days[i].remaining, want);
    });
  }
});
