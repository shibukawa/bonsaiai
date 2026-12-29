import assert from 'node:assert/strict';
import { test } from 'node:test';

import { newTestServer, viewer, wantStatus } from './helpers/server.js';

test('a closed sprint returns its items in order', async (t) => {
  const cases = [
    ['two left over', ['A', 'B', 'C', 'D'], ['B', 'C', 'D'], ['D'], ['B', 'C', 'A', 'D']],
    ['three left over', ['A', 'B', 'C', 'D', 'E'], ['B', 'D', 'E'], [], ['B', 'D', 'E', 'A', 'C']],
    ['started and ready', ['A', 'B', 'C', 'D', 'E'], ['A', 'C', 'E'], ['C'], ['A', 'E', 'B', 'C', 'D']],
  ];
  for (const [name, backlog, planned, done, want] of cases) {
    await t.test(name, async (t) => {
      const ts = await newTestServer(t);
      const shop = await ts.product('Shop');
      const ids = {};
      for (const title of backlog) {
        ids[title] = (await ts.readyItem(shop.id, title, 2)).id;
      }
      const sp = await ts.sprint(shop.id, 'S1', 40);
      for (const title of planned) {
        await ts.plan(sp.id, ids[title]);
      }
      await ts.sprintAction(sp.id, 'start');
      await ts.setStatus(ids[planned[0]], 'in_progress');
      for (const title of done) {
        if (title !== planned[0]) {
          await ts.setStatus(ids[title], 'in_progress');
        }
        await ts.setStatus(ids[title], 'done');
      }
      await ts.sprintAction(sp.id, 'close');

      const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items`);
      wantStatus(r, 200);
      r.json.items.forEach((it, i) => assert.equal(it.rank, i + 1, `${it.title} at place ${i + 1}`));
      assert.deepEqual(r.json.items.map((it) => it.title), want);
    });
  }
});
