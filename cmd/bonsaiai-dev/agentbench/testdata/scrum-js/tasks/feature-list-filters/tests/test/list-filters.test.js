import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dev, master, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

test('the backlog by assignee and kind', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const devId = ts.users[dev].id;
  const masterId = ts.users[master].id;
  const cart = await ts.item(shop.id, { title: 'Cart', assignee_id: devId, labels: ['ui'] });
  const crash = await ts.item(shop.id, { title: 'Crash', kind: 'bug', assignee_id: devId });
  const typo = await ts.item(shop.id, { title: 'Typo', kind: 'bug' });
  const upgrade = await ts.item(shop.id, { title: 'Upgrade Node', kind: 'chore', assignee_id: masterId });
  const search = await ts.item(shop.id, { title: 'Search', assignee_id: devId, labels: ['ui'] });
  const leak = await ts.item(shop.id, { title: 'Leak', kind: 'bug', assignee_id: masterId });
  await ts.item((await ts.product('Blog')).id, { title: 'Posts', kind: 'bug', assignee_id: devId });
  await ts.setStatus(crash.id, 'ready');
  await ts.setStatus(upgrade.id, 'ready');
  wantStatus(await ts.as(owner, 'POST', `/api/items/${leak.id}/move`, { rank: 1 }), 200);

  const cases = [
    ['', [leak.id, cart.id, crash.id, typo.id, upgrade.id, search.id], 6],
    [`?assignee=${devId}`, [cart.id, crash.id, search.id], 3],
    [`?assignee=${masterId}`, [leak.id, upgrade.id], 2],
    [`?assignee=${ts.users[owner].id}`, [], 0],
    ['?assignee=999', [], 0],
    ['?kind=bug', [leak.id, crash.id, typo.id], 3],
    ['?kind=chore', [upgrade.id], 1],
    ['?kind=story', [cart.id, search.id], 2],
    [`?kind=bug&assignee=${devId}`, [crash.id], 1],
    [`?kind=story&assignee=${devId}&label=ui&q=sea`, [search.id], 1],
    ['?kind=bug&status=new', [leak.id, typo.id], 2],
    [`?assignee=${masterId}&status=ready`, [upgrade.id], 1],
    ['?kind=bug&limit=1&offset=1', [crash.id], 3],
  ];
  for (const [query, want, total] of cases) {
    await t.test(query || 'all', async () => {
      const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items${query}`);
      wantStatus(r, 200);
      assert.deepEqual(r.json.items.map((it) => it.id), want);
      assert.equal(r.json.total, total);
    });
  }
  for (const query of ['?kind=epic', '?kind=Bug', '?assignee=dana', '?kind=bug&assignee=x']) {
    await t.test(query, async () => {
      wantError(await ts.as(viewer, 'GET', `/api/products/${shop.id}/items${query}`), 422, 'invalid');
    });
  }
});
