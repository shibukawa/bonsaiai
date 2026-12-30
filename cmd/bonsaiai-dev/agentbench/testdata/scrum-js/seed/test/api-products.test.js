import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { START, dev, master, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

describe('products', () => {
  it('are created, listed, changed and deleted', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    assert.ok(shop.id > 0);
    assert.equal(shop.name, 'Shop');
    assert.equal(new Date(shop.created_at).getTime(), START.getTime());
    const blog = await ts.product('Blog');

    const list = await ts.as(viewer, 'GET', '/api/products');
    wantStatus(list, 200);
    assert.deepEqual(list.json.products.map((p) => p.id), [shop.id, blog.id]);

    const path = `/api/products/${blog.id}`;
    const patched = await ts.as(owner, 'PATCH', path, { description: 'Posts and pages' });
    wantStatus(patched, 200);
    assert.equal(patched.json.name, 'Blog');
    assert.equal(patched.json.description, 'Posts and pages');
    wantStatus(await ts.as(viewer, 'GET', path), 200);

    wantStatus(await ts.as(owner, 'DELETE', path), 204);
    wantError(await ts.as(viewer, 'GET', path), 404, 'not_found');
    assert.equal(ts.changes, 4, 'two creates, a patch and a delete');
  });

  it('refuse what is not allowed or not valid', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const path = `/api/products/${shop.id}`;
    wantError(await ts.as(master, 'POST', '/api/products', { name: 'X' }), 403, 'forbidden');
    wantError(await ts.as(owner, 'POST', '/api/products', { name: '' }), 422, 'invalid');
    wantError(await ts.as(owner, 'PATCH', path, { name: 7 }), 422, 'invalid');
    wantError(await ts.as(dev, 'DELETE', path), 403, 'forbidden');
    wantError(await ts.as(viewer, 'GET', '/api/products/999'), 404, 'not_found');
    wantError(await ts.as(viewer, 'GET', '/api/products/abc'), 404, 'not_found');
    assert.equal(ts.changes, 1, 'failures change nothing');
  });

  it('with an active sprint cannot be deleted', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const sp = await ts.sprint(shop.id, 'S1', 10);
    await ts.sprintAction(sp.id, 'start');
    wantError(await ts.as(owner, 'DELETE', `/api/products/${shop.id}`), 409, 'conflict');
    await ts.sprintAction(sp.id, 'close');
    wantStatus(await ts.as(owner, 'DELETE', `/api/products/${shop.id}`), 204);
  });
});
