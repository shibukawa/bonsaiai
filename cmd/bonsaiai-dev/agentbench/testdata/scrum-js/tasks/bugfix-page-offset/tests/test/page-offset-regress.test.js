import assert from 'node:assert/strict';
import { test } from 'node:test';

import { newTestServer, viewer, wantStatus } from './helpers/server.js';

test('a backlog page past the end', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  for (const title of ['A', 'B', 'C']) {
    await ts.item(shop.id, { title });
  }
  const empty = await ts.product('Empty');
  const cases = [
    [shop.id, '?offset=2', ['C'], 3, 50, 2],
    [shop.id, '?offset=3', [], 3, 50, 3],
    [shop.id, '?limit=2&offset=4', [], 3, 2, 4],
    [shop.id, '?offset=10', [], 3, 50, 10],
    [empty.id, '?offset=5', [], 0, 50, 5],
  ];
  for (const [product, query, items, total, limit, offset] of cases) {
    await t.test(query, async () => {
      const r = await ts.as(viewer, 'GET', `/api/products/${product}/items${query}`);
      wantStatus(r, 200);
      assert.ok(Array.isArray(r.json.items), r.text);
      assert.deepEqual(r.json.items.map((it) => it.title), items);
      assert.deepEqual([r.json.total, r.json.limit, r.json.offset], [total, limit, offset]);
    });
  }
});
