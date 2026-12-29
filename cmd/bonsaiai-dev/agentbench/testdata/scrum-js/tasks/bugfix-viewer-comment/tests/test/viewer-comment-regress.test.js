import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dev, master, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

test('a viewer may not comment', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const item = await ts.item(shop.id, { title: 'Cart' });
  const path = `/api/items/${item.id}/comments`;
  const count = async () => {
    const r = await ts.as(viewer, 'GET', path);
    wantStatus(r, 200);
    return r.json.comments.length;
  };

  await t.test('viewer', async () => {
    wantError(await ts.as(viewer, 'POST', path, { body: 'Looks great!' }), 403, 'forbidden');
    assert.equal(await count(), 0, "a comment after a viewer's was refused");
  });
  for (const [i, role] of [dev, master, owner].entries()) {
    await t.test(role, async () => {
      wantStatus(await ts.as(role, 'POST', path, { body: `From the ${role}` }), 201);
      assert.equal(await count(), i + 1);
    });
  }
});
