import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { MINUTE } from '../src/clock.js';
import { dev, master, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

describe('items', () => {
  it('are created at the bottom of the backlog', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const first = await ts.item(shop.id, { title: 'Cart' });
    const second = await ts.item(shop.id, {
      title: 'Crash on checkout',
      kind: 'bug',
      points: 3,
      labels: ['Checkout'],
      assignee_id: ts.users[dev].id,
    });
    assert.equal(first.rank, 1);
    assert.equal(second.rank, 2);
    assert.equal(first.kind, 'story');
    assert.equal(first.status, 'new');
    assert.deepEqual(second.labels, ['checkout']);
    assert.equal(second.assignee_id, ts.users[dev].id);

    const r = await ts.as(viewer, 'GET', `/api/items/${second.id}`);
    wantStatus(r, 200);
    assert.equal(r.json.title, 'Crash on checkout');
    assert.equal(r.json.product_id, shop.id);
    assert.match(r.text, /"sprint_id": 0/);
    const plain = await ts.as(viewer, 'GET', `/api/items/${first.id}`);
    assert.match(plain.text, /"labels": \[\]/);
  });

  it('refuse bad fields with the field named', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const path = `/api/products/${shop.id}/items`;
    const cases = [
      [owner, { title: '' }, 422, 'title'],
      [owner, { title: 'x', points: 4 }, 422, 'points'],
      [owner, { title: 'x', points: 'five' }, 422, 'points'],
      [owner, { title: 'x', kind: 'epic' }, 422, 'kind'],
      [owner, { title: 'x', assignee_id: 99 }, 422, 'assignee_id'],
      [owner, { title: 'x', assignee_id: ts.users[viewer].id }, 422, 'assignee_id'],
      [owner, { title: 'x', labels: ['no spaces'] }, 422, 'labels'],
      [owner, { title: 'x', status: 'done' }, 400, undefined],
      [owner, '{"title": ', 400, undefined],
      [dev, { title: 'x' }, 403, undefined],
    ];
    for (const [role, body, status, field] of cases) {
      const r = await ts.as(role, 'POST', path, body);
      wantStatus(r, status);
      assert.equal(r.json.error.field, field, `${JSON.stringify(body)}: field`);
    }
    wantError(await ts.as(owner, 'POST', '/api/products/999/items', { title: 'x' }), 404, 'not_found');
  });

  it('change the fields given', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const it = await ts.item(shop.id, { title: 'Cart', labels: ['ui'] });
    const path = `/api/items/${it.id}`;

    ts.clock.advance(MINUTE);
    const r = await ts.as(owner, 'PATCH', path, { points: 8, description: 'Keep picks' });
    wantStatus(r, 200);
    assert.equal(r.json.points, 8);
    assert.equal(r.json.description, 'Keep picks');
    assert.equal(r.json.title, 'Cart');
    assert.deepEqual(r.json.labels, ['ui']);
    assert.ok(new Date(r.json.updated_at) > new Date(r.json.created_at));

    wantError(await ts.as(dev, 'PATCH', path, { title: 'x' }), 403, 'forbidden');
    wantError(await ts.as(owner, 'PATCH', path, { rank: 1 }), 400, 'bad_request');
    await ts.setStatus(it.id, 'ready');
    wantError(await ts.as(owner, 'PATCH', path, { points: 0 }), 409, 'conflict');
  });

  it('in a sprint keep it within its capacity', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 8);
    const it = await ts.readyItem(shop.id, 'Cart', 5);
    await ts.plan(sp.id, it.id);
    wantError(await ts.as(owner, 'PATCH', `/api/items/${it.id}`, { points: 13 }), 409, 'conflict');
    wantStatus(await ts.as(owner, 'PATCH', `/api/items/${it.id}`, { points: 8 }), 200);
  });
});

describe('the backlog list', () => {
  it('filters and pages', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const cart = await ts.item(shop.id, { title: 'Cart', labels: ['ui'] });
    const pay = await ts.item(shop.id, { title: 'Payment', points: 5, description: 'Cards first' });
    const search = await ts.item(shop.id, { title: 'Search', labels: ['ui'] });
    await ts.item((await ts.product('Blog')).id, { title: 'Posts' });
    await ts.setStatus(pay.id, 'ready');

    const cases = [
      ['', [cart.id, pay.id, search.id]],
      ['?status=ready', [pay.id]],
      ['?label=ui', [cart.id, search.id]],
      ['?q=cards', [pay.id]],
      ['?q=CART&label=ui', [cart.id]],
      ['?limit=2', [cart.id, pay.id]],
      ['?limit=2&offset=2', [search.id]],
      ['?offset=1', [pay.id, search.id]],
    ];
    for (const [query, want] of cases) {
      const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items${query}`);
      wantStatus(r, 200);
      assert.deepEqual(r.json.items.map((it) => it.id), want, query);
    }

    const r = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items?limit=1&offset=1`);
    assert.equal(r.json.total, 3);
    assert.equal(r.json.limit, 1);
    assert.equal(r.json.offset, 1);
    for (const q of ['?status=doing', '?limit=x', '?limit=1000', '?offset=-1']) {
      wantError(await ts.as(viewer, 'GET', `/api/products/${shop.id}/items${q}`), 422, 'invalid');
    }
    wantError(await ts.as(viewer, 'GET', '/api/products/999/items'), 404, 'not_found');
  });
});

describe('ranking', () => {
  it('moves an item up, the others making room', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const items = [];
    for (const title of ['A', 'B', 'C', 'D']) {
      items.push(await ts.item(shop.id, { title }));
    }
    const ids = Object.fromEntries(items.map((it) => [it.title, it.id]));

    const r = await ts.as(owner, 'POST', `/api/items/${ids.C}/move`, { rank: 1 });
    wantStatus(r, 200);
    assert.equal(r.json.rank, 1);
    assert.deepEqual(await ts.backlog(shop.id), [ids.C, ids.A, ids.B, ids.D]);

    wantStatus(await ts.as(owner, 'POST', `/api/items/${ids.D}/move`, { rank: 3 }), 200);
    assert.deepEqual(await ts.backlog(shop.id), [ids.C, ids.A, ids.D, ids.B]);

    const path = `/api/items/${ids.A}/move`;
    wantError(await ts.as(owner, 'POST', path, { rank: 0 }), 422, 'invalid');
    wantError(await ts.as(owner, 'POST', path, { rank: 5 }), 422, 'invalid');
    wantError(await ts.as(master, 'POST', path, { rank: 1 }), 403, 'forbidden');
    wantError(await ts.as(owner, 'POST', '/api/items/999/move', { rank: 1 }), 404, 'not_found');
  });
});

describe('item status', () => {
  it('follows the workflow', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 20);
    const story = await ts.readyItem(shop.id, 'Cart', 5);
    const unestimated = await ts.item(shop.id, { title: 'Search' });
    const path = (id) => `/api/items/${id}/status`;

    wantError(await ts.as(dev, 'POST', path(story.id), { status: 'in_progress' }), 409, 'conflict');
    await ts.plan(sp.id, story.id);
    await ts.sprintAction(sp.id, 'start');
    assert.equal((await ts.setStatus(story.id, 'in_progress')).status, 'in_progress');
    await ts.setStatus(story.id, 'done');

    wantError(await ts.as(dev, 'POST', path(unestimated.id), { status: 'ready' }), 409, 'conflict');
    wantError(await ts.as(dev, 'POST', path(unestimated.id), { status: 'doing' }), 422, 'invalid');
    wantError(await ts.as(dev, 'POST', path(unestimated.id), {}), 422, 'invalid');
    wantError(await ts.as(viewer, 'POST', path(unestimated.id), { status: 'ready' }), 403, 'forbidden');
    wantError(await ts.as(dev, 'POST', path(unestimated.id), { status: 'removed' }), 403, 'forbidden');

    const r = await ts.as(owner, 'POST', path(unestimated.id), { status: 'removed' });
    wantStatus(r, 200);
    assert.equal(r.json.status, 'removed');
    assert.equal(r.json.rank, 0);
  });

  it('removed takes the item out of the ranking', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const a = await ts.item(shop.id, { title: 'A' });
    const b = await ts.item(shop.id, { title: 'B' });
    const c = await ts.item(shop.id, { title: 'C' });
    wantError(await ts.as(master, 'DELETE', `/api/items/${b.id}`), 403, 'forbidden');
    wantStatus(await ts.as(owner, 'DELETE', `/api/items/${b.id}`), 204);
    assert.deepEqual(await ts.backlog(shop.id), [a.id, c.id]);
    const removed = await ts.as(viewer, 'GET', `/api/products/${shop.id}/items?status=removed`);
    assert.deepEqual(removed.json.items.map((it) => it.id), [b.id]);
    const after = await ts.as(viewer, 'GET', `/api/items/${c.id}`);
    assert.equal(after.json.rank, 2);
    wantError(await ts.as(owner, 'DELETE', `/api/items/${b.id}`), 409, 'conflict');
  });
});
