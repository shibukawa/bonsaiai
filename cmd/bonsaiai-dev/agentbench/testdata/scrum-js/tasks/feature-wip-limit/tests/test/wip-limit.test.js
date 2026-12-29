import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dev, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

/** Checks the wip_limit of a product's JSON. */
function wantWipLimit(p, want) {
  assert.equal(p.wip_limit, want, `product ${p.id}: wip_limit ${p.wip_limit}, want ${want}`);
}

test('the wip_limit of a product', async (t) => {
  const ts = await newTestServer(t);
  let id;
  await t.test('create', async () => {
    const r = await ts.as(owner, 'POST', '/api/products', { name: 'Shop', wip_limit: 2 });
    wantStatus(r, 201);
    wantWipLimit(r.json, 2);
    id = r.json.id;
    const got = await ts.as(viewer, 'GET', `/api/products/${id}`);
    wantStatus(got, 200);
    wantWipLimit(got.json, 2);
  });
  await t.test('default', async () => {
    const r = await ts.as(owner, 'POST', '/api/products', { name: 'Blog' });
    wantStatus(r, 201);
    wantWipLimit(r.json, 0);
  });
  await t.test('change', async () => {
    const r = await ts.as(owner, 'PATCH', `/api/products/${id}`, { wip_limit: 3 });
    wantStatus(r, 200);
    wantWipLimit(r.json, 3);
    const renamed = await ts.as(owner, 'PATCH', `/api/products/${id}`, { name: 'Shop 2' });
    wantStatus(renamed, 200);
    wantWipLimit(renamed.json, 3);
    const list = await ts.as(viewer, 'GET', '/api/products');
    wantStatus(list, 200);
    assert.equal(list.json.products.length, 2);
    wantWipLimit(list.json.products[0], 3);
  });
  await t.test('negative', async () => {
    wantError(await ts.as(owner, 'POST', '/api/products', { name: 'X', wip_limit: -1 }), 422, 'invalid');
    wantError(await ts.as(owner, 'PATCH', `/api/products/${id}`, { wip_limit: -2 }), 422, 'invalid');
  });
});

test('the wip_limit stops starting more work', async (t) => {
  // setup makes a product with the limit and n ready items in its active sprint.
  const setup = async (t, limit, n) => {
    const ts = await newTestServer(t);
    const r = await ts.as(owner, 'POST', '/api/products', { name: 'Shop', wip_limit: limit });
    wantStatus(r, 201);
    const shop = r.json;
    const sp = await ts.sprint(shop.id, 'S1', 40);
    const items = [];
    for (let i = 0; i < n; i++) {
      const it = await ts.readyItem(shop.id, `Story ${i + 1}`, 2);
      await ts.plan(sp.id, it.id);
      items.push(it);
    }
    await ts.sprintAction(sp.id, 'start');
    return { ts, shopId: shop.id, items };
  };
  const start = (ts, it) => ts.as(dev, 'POST', `/api/items/${it.id}/status`, { status: 'in_progress' });

  await t.test('at the limit', async (t) => {
    const { ts, items } = await setup(t, 2, 3);
    await ts.setStatus(items[0].id, 'in_progress');
    await ts.setStatus(items[1].id, 'in_progress');
    wantError(await start(ts, items[2]), 409, 'conflict');
    assert.equal((await ts.as(viewer, 'GET', `/api/items/${items[2].id}`)).json.status, 'ready');
    await ts.setStatus(items[0].id, 'done');
    wantStatus(await start(ts, items[2]), 200);
  });
  await t.test('reopening counts', async (t) => {
    const { ts, items } = await setup(t, 1, 2);
    await ts.setStatus(items[0].id, 'in_progress');
    await ts.setStatus(items[0].id, 'done');
    await ts.setStatus(items[1].id, 'in_progress');
    wantStatus(await start(ts, items[0]), 409);
  });
  await t.test('raised limit', async (t) => {
    const { ts, shopId, items } = await setup(t, 1, 2);
    await ts.setStatus(items[0].id, 'in_progress');
    wantStatus(await start(ts, items[1]), 409);
    wantStatus(await ts.as(owner, 'PATCH', `/api/products/${shopId}`, { wip_limit: 2 }), 200);
    wantStatus(await start(ts, items[1]), 200);
  });
  await t.test('no limit', async (t) => {
    const { ts, items } = await setup(t, 0, 4);
    for (const it of items) {
      wantStatus(await start(ts, it), 200);
    }
  });
  await t.test('other products', async (t) => {
    const { ts, items } = await setup(t, 1, 1);
    const other = await ts.product('Blog');
    const sp = await ts.sprint(other.id, 'B1', 40);
    const posts = [];
    for (let i = 0; i < 2; i++) {
      const it = await ts.readyItem(other.id, `Post ${i}`, 2);
      await ts.plan(sp.id, it.id);
      posts.push(it);
    }
    await ts.sprintAction(sp.id, 'start');
    for (const it of posts) {
      await ts.setStatus(it.id, 'in_progress');
    }
    wantStatus(await start(ts, items[0]), 200);
  });
});
