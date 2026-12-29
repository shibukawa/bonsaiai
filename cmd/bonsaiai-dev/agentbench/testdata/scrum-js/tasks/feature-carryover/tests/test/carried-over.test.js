import assert from 'node:assert/strict';
import { test } from 'node:test';

import { newTestServer, owner, viewer, wantStatus } from './helpers/server.js';

/** Returns the carried_over of a sprint's summary, failing if it is missing. */
async function carriedOver(ts, sprintId) {
  const r = await ts.as(viewer, 'GET', `/api/sprints/${sprintId}/summary`);
  wantStatus(r, 200);
  assert.ok(Array.isArray(r.json.carried_over), `no carried_over in ${r.text}`);
  return r.json.carried_over;
}

test('the summary of a sprint tells what it carried over', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const a = await ts.readyItem(shop.id, 'A', 3);
  const b = await ts.readyItem(shop.id, 'B', 5);
  const c = await ts.readyItem(shop.id, 'C', 2);
  const d = await ts.readyItem(shop.id, 'D', 1);
  const e = await ts.readyItem(shop.id, 'E', 8);
  const sp = await ts.sprint(shop.id, 'S1', 30);
  for (const it of [e, b, d, a]) {
    await ts.plan(sp.id, it.id);
  }

  await t.test('planned', async () => {
    assert.deepEqual(await carriedOver(ts, sp.id), []);
  });
  await ts.sprintAction(sp.id, 'start');
  await ts.setStatus(a.id, 'in_progress');
  await ts.setStatus(a.id, 'done');
  await ts.setStatus(e.id, 'in_progress');
  await t.test('active', async () => {
    assert.deepEqual(await carriedOver(ts, sp.id), []);
  });
  await ts.sprintAction(sp.id, 'close');
  const want = [b.id, d.id, e.id];
  await t.test('closed', async () => {
    assert.deepEqual(await carriedOver(ts, sp.id), want);
    assert.deepEqual((await ts.backlog(shop.id)).slice(0, 3), want);
  });
  await t.test('kept after later changes', async () => {
    wantStatus(await ts.as(owner, 'POST', `/api/items/${e.id}/move`, { rank: 1 }), 200);
    const next = await ts.sprint(shop.id, 'S2', 30);
    await ts.plan(next.id, d.id);
    await ts.plan(next.id, c.id);
    await ts.sprintAction(next.id, 'start');
    await ts.setStatus(d.id, 'in_progress');
    await ts.setStatus(d.id, 'done');
    assert.deepEqual(await carriedOver(ts, sp.id), want, 'after later changes');
    await ts.sprintAction(next.id, 'close');
    assert.deepEqual(await carriedOver(ts, next.id), [c.id], 'second sprint');
  });
});

test('the summary of a sprint that carried nothing over', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const a = await ts.readyItem(shop.id, 'A', 3);
  await ts.readyItem(shop.id, 'Not planned', 5);
  const sp = await ts.sprint(shop.id, 'S1', 30);
  await ts.plan(sp.id, a.id);
  await ts.sprintAction(sp.id, 'start');
  await ts.setStatus(a.id, 'in_progress');
  await ts.setStatus(a.id, 'done');
  await ts.sprintAction(sp.id, 'close');
  assert.deepEqual(await carriedOver(ts, sp.id), []);
  const empty = await ts.sprint(shop.id, 'S2', 30);
  await ts.sprintAction(empty.id, 'start');
  await ts.sprintAction(empty.id, 'close');
  assert.deepEqual(await carriedOver(ts, empty.id), [], 'an empty sprint');
});
