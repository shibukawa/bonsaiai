import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { DAY, SESSION_TTL, dev, master, newTestServer, owner, viewer, wantError, wantStatus } from './helpers/server.js';

describe('login', () => {
  it('starts a session for the address, in any case', async (t) => {
    const ts = await newTestServer(t);
    const r = await ts.do('', 'POST', '/api/login', '{"email": "DANA@example.com"}');
    wantStatus(r, 200);
    assert.ok(r.json.token);
    assert.equal(r.json.user.role, 'developer');

    const me = await ts.do(r.json.token, 'GET', '/api/me');
    wantStatus(me, 200);
    assert.equal(me.json.email, 'dana@example.com');
    assert.equal(ts.changes, 0, 'logging in counts as a change');
  });

  const bad = [
    ['{"email": "nobody@example.com"}', 401, 'unauthorized'],
    ['{"email": ""}', 422, 'invalid'],
    ['{"email": 42}', 422, 'invalid'],
    ['{"email": "dana@example.com"', 400, 'bad_request'],
    ['{"email": "dana@example.com", "password": "x"}', 400, 'bad_request'],
    ['{"email": "dana@example.com"} {}', 400, 'bad_request'],
    ['', 400, 'bad_request'],
  ];
  for (const [body, status, code] of bad) {
    it(`answers ${status} to ${body || 'no body'}`, async (t) => {
      const ts = await newTestServer(t);
      wantError(await ts.do('', 'POST', '/api/login', body), status, code);
    });
  }
});

describe('authentication', () => {
  it('needs a valid token that has not expired', async (t) => {
    const ts = await newTestServer(t);
    wantError(await ts.do('', 'GET', '/api/me'), 401, 'unauthorized');
    wantError(await ts.do('not-a-token', 'GET', '/api/products'), 401, 'unauthorized');
    ts.clock.advance(SESSION_TTL + DAY);
    wantError(await ts.as(owner, 'GET', '/api/me'), 401, 'unauthorized');
  });
});

describe('users', () => {
  it('lists the team and lets the product owner add to it', async (t) => {
    const ts = await newTestServer(t);
    const r = await ts.as(viewer, 'GET', '/api/users');
    wantStatus(r, 200);
    assert.equal(r.json.users.length, 4);

    const nia = { name: 'Nia New', email: 'nia@example.com', role: 'developer' };
    const created = await ts.as(owner, 'POST', '/api/users', nia);
    wantStatus(created, 201);
    assert.ok(created.json.id > 0);
    assert.equal(created.json.role, 'developer');

    wantError(await ts.as(owner, 'POST', '/api/users', nia), 409, 'conflict');
    wantError(await ts.as(master, 'POST', '/api/users', nia), 403, 'forbidden');
    const e = wantError(
      await ts.as(owner, 'POST', '/api/users', { name: 'X', email: 'x@example.com', role: 'admin' }),
      422,
      'invalid',
    );
    assert.equal(e.field, 'role');
    wantError(await ts.as(dev, 'POST', '/api/users', { name: 'X', email: 'x@example.com', role: 'viewer' }), 403, 'forbidden');
  });
});
