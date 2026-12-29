import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { dev, master, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

describe('comments', () => {
  it('are written by the team and read by all', async (t) => {
    const ts = await newTestServer(t);
    const shop = await ts.product('Shop');
    const item = await ts.item(shop.id, { title: 'Cart' });
    const path = `/api/items/${item.id}/comments`;

    for (const role of [dev, master, owner]) {
      const r = await ts.as(role, 'POST', path, { body: `From the ${role}` });
      wantStatus(r, 201);
      assert.equal(r.json.author_id, ts.users[role].id);
      assert.equal(r.json.item_id, item.id);
    }
    const r = await ts.as(viewer, 'GET', path);
    wantStatus(r, 200);
    assert.equal(r.json.comments.length, 3);
    assert.equal(r.json.comments[0].body, 'From the developer');

    wantError(await ts.as(dev, 'POST', path, { body: '' }), 422, 'invalid');
    wantError(await ts.as(dev, 'POST', path, { body: 'x'.repeat(2001) }), 422, 'invalid');
    wantError(await ts.as(dev, 'POST', '/api/items/999/comments', { body: 'x' }), 404, 'not_found');
    wantError(await ts.as(viewer, 'GET', '/api/items/999/comments'), 404, 'not_found');
  });
});
