import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dev, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

/** Checks the blocked and blocked_reason of an item's JSON. */
function wantBlocked(it, blocked, reason) {
  assert.ok('blocked' in it && 'blocked_reason' in it, `item ${it.id} has no blocked or blocked_reason in its JSON`);
  assert.deepEqual([it.blocked, it.blocked_reason], [blocked, reason], `item ${it.id}`);
}

test('blocking an item', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const it = await ts.item(shop.id, { title: 'Pay by card', points: 5 });
  const path = `/api/items/${it.id}`;

  await t.test('new item', async () => {
    const r = await ts.as(owner, 'POST', `/api/products/${shop.id}/items`, { title: 'Other' });
    wantStatus(r, 201);
    wantBlocked(r.json, false, '');
    const got = await ts.as(viewer, 'GET', path);
    wantStatus(got, 200);
    wantBlocked(got.json, false, '');
  });
  await t.test('block', async () => {
    const r = await ts.as(owner, 'PATCH', path, { blocked: true, blocked_reason: '  Waiting for the keys ' });
    wantStatus(r, 200);
    wantBlocked(r.json, true, 'Waiting for the keys');
    const got = await ts.as(viewer, 'GET', path);
    wantStatus(got, 200);
    wantBlocked(got.json, true, 'Waiting for the keys');
    assert.equal(got.json.title, 'Pay by card');
    assert.equal(got.json.points, 5);
  });
  await t.test('other fields keep it blocked', async () => {
    const r = await ts.as(owner, 'PATCH', path, { title: 'Pay by card or bank' });
    wantStatus(r, 200);
    wantBlocked(r.json, true, 'Waiting for the keys');
    const again = await ts.as(owner, 'PATCH', path, { blocked_reason: 'Waiting for legal' });
    wantStatus(again, 200);
    wantBlocked(again.json, true, 'Waiting for legal');
  });
  await t.test('unblock clears the reason', async () => {
    const r = await ts.as(owner, 'PATCH', path, { blocked: false });
    wantStatus(r, 200);
    wantBlocked(r.json, false, '');
  });
  await t.test('errors', async () => {
    wantError(await ts.as(owner, 'PATCH', path, { blocked: true, blocked_reason: 'x'.repeat(201) }), 422, 'invalid');
    wantError(await ts.as(owner, 'PATCH', path, { blocked: 'yes' }), 422, 'invalid');
    wantError(await ts.as(dev, 'PATCH', path, { blocked: true }), 403, 'forbidden');
    wantBlocked((await ts.as(viewer, 'GET', path)).json, false, '');
  });
});

test('a blocked item cannot be done', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const sp = await ts.sprint(shop.id, 'S1', 20);
  const a = await ts.readyItem(shop.id, 'A', 3);
  await ts.plan(sp.id, a.id);
  await ts.sprintAction(sp.id, 'start');
  await ts.setStatus(a.id, 'in_progress');
  const path = `/api/items/${a.id}`;

  wantStatus(await ts.as(owner, 'PATCH', path, { blocked: true, blocked_reason: 'Needs a decision' }), 200);
  await t.test('blocked', async () => {
    wantError(await ts.as(dev, 'POST', `${path}/status`, { status: 'done' }), 409, 'conflict');
    assert.equal((await ts.as(viewer, 'GET', path)).json.status, 'in_progress');
  });
  await t.test('unblocked', async () => {
    wantStatus(await ts.as(owner, 'PATCH', path, { blocked: false }), 200);
    assert.equal((await ts.setStatus(a.id, 'done')).status, 'done');
  });
  await t.test('other moves', async () => {
    const b = await ts.item(shop.id, { title: 'B', points: 2 });
    wantStatus(await ts.as(owner, 'PATCH', `/api/items/${b.id}`, { blocked: true }), 200);
    assert.equal((await ts.setStatus(b.id, 'ready')).status, 'ready');
  });
});

test('the backlog filtered by blocked', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const a = await ts.item(shop.id, { title: 'A', labels: ['ui'] });
  const b = await ts.item(shop.id, { title: 'B', points: 3 });
  const c = await ts.item(shop.id, { title: 'C', labels: ['ui'] });
  const d = await ts.item(shop.id, { title: 'D' });
  for (const it of [b, c]) {
    wantStatus(await ts.as(owner, 'PATCH', `/api/items/${it.id}`, { blocked: true }), 200);
  }
  await ts.setStatus(b.id, 'ready');

  const cases = [
    ['', [a.id, b.id, c.id, d.id]],
    ['?blocked=true', [b.id, c.id]],
    ['?blocked=false', [a.id, d.id]],
    ['?blocked=true&label=ui', [c.id]],
    ['?blocked=true&status=ready', [b.id]],
    ['?blocked=false&limit=1&offset=1', [d.id]],
  ];
  for (const [query, want] of cases) {
    await t.test(query || 'all', async () => {
      const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items${query}`);
      wantStatus(r, 200);
      assert.deepEqual(r.json.items.map((it) => it.id), want);
      if (query === '?blocked=false&limit=1&offset=1') {
        assert.equal(r.json.total, 2);
      }
    });
  }
  await t.test('bad value', async () => {
    wantError(await ts.as(viewer, 'GET', `/api/products/${shop.id}/items?blocked=maybe`), 422, 'invalid');
  });
});
