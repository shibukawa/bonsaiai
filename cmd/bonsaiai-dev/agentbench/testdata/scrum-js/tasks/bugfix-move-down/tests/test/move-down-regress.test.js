import assert from 'node:assert/strict';
import { test } from 'node:test';

import { newTestServer, owner, viewer, wantStatus } from './helpers/server.js';

test('moving an item down the backlog', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const byTitle = {};
  for (const title of ['A', 'B', 'C', 'D', 'E']) {
    byTitle[title] = (await ts.item(shop.id, { title })).id;
  }
  const backlog = async () => {
    const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items`);
    wantStatus(r, 200);
    return { names: r.json.items.map((it) => it.title), ranks: r.json.items.map((it) => it.rank) };
  };
  const steps = [
    ['A', 3, ['B', 'C', 'A', 'D', 'E']],
    ['B', 5, ['C', 'A', 'D', 'E', 'B']],
    ['C', 2, ['A', 'C', 'D', 'E', 'B']],
    ['D', 4, ['A', 'C', 'E', 'D', 'B']],
  ];
  for (const [move, rank, want] of steps) {
    await t.test(`${move} to ${rank}`, async () => {
      const r = await ts.as(owner, 'POST', `/api/items/${byTitle[move]}/move`, { rank });
      wantStatus(r, 200);
      assert.equal(r.json.rank, rank);
      const { names, ranks } = await backlog();
      assert.deepEqual(names, want);
      assert.deepEqual(ranks, [1, 2, 3, 4, 5]);
    });
  }
});
