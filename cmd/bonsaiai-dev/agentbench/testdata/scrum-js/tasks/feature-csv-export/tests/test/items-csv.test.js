import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dev, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

/** Reads CSV text (RFC 4180) into rows of fields. */
function parseCSV(text) {
  const rows = [];
  let row = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (c === '"') {
        quoted = false;
      } else {
        field += c;
      }
    } else if (c === '"' && field === '') {
      quoted = true;
    } else if (c === ',') {
      row.push(field);
      field = '';
    } else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += c;
    }
  }
  assert.ok(!quoted, `a quote is not closed in\n${text}`);
  if (field !== '' || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

/** Reads a CSV export, checking its status, type and header, and returns its rows. */
async function csvRows(ts, role, path) {
  const r = await ts.as(role, 'GET', path);
  wantStatus(r, 200);
  assert.match(r.headers.get('content-type') ?? '', /^text\/csv/);
  const rows = parseCSV(r.text);
  assert.deepEqual(rows[0], ['id', 'rank', 'title', 'kind', 'status', 'points', 'sprint_id'], r.text);
  return rows.slice(1);
}

test('exporting the backlog as CSV', async (t) => {
  const ts = await newTestServer(t);
  const shop = await ts.product('Shop');
  const cart = await ts.item(shop.id, { title: 'Cart', labels: ['ui'] });
  const crash = await ts.item(shop.id, { title: 'Crash on "save", sometimes', kind: 'bug' });
  const pay = await ts.readyItem(shop.id, 'Pay', 5);
  const chore = await ts.item(shop.id, { title: 'Upgrade Node', kind: 'chore', points: 2 });
  const sp = await ts.sprint(shop.id, 'S1', 20);
  await ts.plan(sp.id, pay.id);
  wantStatus(await ts.as(owner, 'POST', `/api/items/${pay.id}/move`, { rank: 1 }), 200);
  const path = `/api/products/${shop.id}/items.csv`;
  const row = (it, rank, status, points, sprint) => [it.id, rank, it.title, it.kind, status, points, sprint].map(String);

  await t.test('backlog', async () => {
    assert.deepEqual(await csvRows(ts, viewer, path), [
      row(pay, 1, 'ready', 5, sp.id),
      row(cart, 2, 'new', 0, 0),
      row(crash, 3, 'new', 0, 0),
      row(chore, 4, 'new', 2, 0),
    ]);
  });
  await t.test('quoting', async () => {
    const r = await ts.as(viewer, 'GET', path);
    assert.ok(r.text.includes('"Crash on ""save"", sometimes"'), `title not quoted:\n${r.text}`);
  });
  await t.test('filters', async () => {
    const cases = [
      ['?status=ready', [pay.id]],
      ['?label=ui', [cart.id]],
      ['?q=crash', [crash.id]],
      ['?limit=2', [pay.id, cart.id]],
      ['?limit=2&offset=2', [crash.id, chore.id]],
      ['?status=done', []],
    ];
    for (const [query, want] of cases) {
      const rows = await csvRows(ts, dev, path + query);
      assert.deepEqual(rows.map((r) => Number(r[0])), want, query);
    }
  });
  await t.test('empty product', async () => {
    const blog = await ts.product('Blog');
    assert.deepEqual(await csvRows(ts, owner, `/api/products/${blog.id}/items.csv`), []);
  });
  await t.test('errors', async () => {
    wantError(await ts.do('', 'GET', path), 401, 'unauthorized');
    wantError(await ts.as(viewer, 'GET', '/api/products/999/items.csv'), 404, 'not_found');
    wantError(await ts.as(viewer, 'GET', `${path}?status=doing`), 422, 'invalid');
    wantError(await ts.as(viewer, 'GET', `${path}?limit=x`), 422, 'invalid');
  });
});
