import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { Action, can, ForbiddenError, requireAction } from '../src/auth/roles.js';
import { DEFAULT_TTL, Sessions } from '../src/auth/sessions.js';
import { bearerToken } from '../src/auth/token.js';
import { FakeClock, HOUR, MINUTE, SystemClock } from '../src/clock.js';

describe('roles', () => {
  it('grant each role what the one below may, and more', () => {
    assert.ok(can('viewer', Action.READ));
    assert.ok(!can('viewer', Action.CHANGE_STATUS));
    assert.ok(can('developer', Action.MANAGE_TASKS));
    assert.ok(!can('developer', Action.MANAGE_SPRINTS));
    assert.ok(can('scrum_master', Action.MANAGE_SPRINTS));
    assert.ok(!can('scrum_master', Action.RANK_ITEMS));
    for (const a of Object.values(Action)) {
      assert.ok(can('product_owner', a), a);
    }
    assert.ok(!can('admin', Action.READ));
  });

  it('refuse with a message that says who may not do what', () => {
    requireAction({ role: 'developer' }, Action.CHANGE_STATUS);
    assert.throws(
      () => requireAction({ role: 'scrum_master' }, Action.REMOVE_ITEMS),
      (err) => err instanceof ForbiddenError && err.message === 'a scrum master may not remove items',
    );
  });
});

describe('sessions', () => {
  it('last a while after their last use', () => {
    const clock = new FakeClock(new Date('2025-03-03T09:00:00Z'));
    const s = new Sessions(clock, HOUR);
    const token = s.create(7);
    assert.match(token, /^[0-9a-f]{48}$/);
    assert.notEqual(s.create(7), token);
    clock.advance(50 * MINUTE);
    assert.equal(s.lookup(token), 7);
    clock.advance(50 * MINUTE);
    assert.equal(s.lookup(token), 7, 'a lookup extends the session');
    clock.advance(HOUR);
    assert.equal(s.lookup(token), null);
    assert.equal(s.size, 1, 'the expired session is gone, the other is kept');
    assert.equal(s.lookup('nope'), null);
  });

  it('can be revoked', () => {
    const s = new Sessions(new SystemClock());
    assert.equal(s.ttl, DEFAULT_TTL);
    const token = s.create(1);
    s.revoke(token);
    assert.equal(s.lookup(token), null);
  });

  it('are found from an Authorization header', () => {
    assert.equal(bearerToken('Bearer abc'), 'abc');
    assert.equal(bearerToken('  bearer   abc  '), 'abc');
    assert.equal(bearerToken('Basic abc'), '');
    assert.equal(bearerToken('Bearer'), '');
    assert.equal(bearerToken(undefined), '');
  });
});

describe('clocks', () => {
  it('stand still until they are set', () => {
    const t = new Date('2025-03-03T09:00:00Z');
    const clock = new FakeClock(t);
    assert.equal(clock.now().getTime(), t.getTime());
    clock.now().setTime(0);
    assert.equal(clock.now().getTime(), t.getTime(), 'now returns a copy');
    clock.advance(HOUR);
    assert.equal(clock.now().toISOString(), '2025-03-03T10:00:00.000Z');
    clock.set(new Date('2026-01-01T00:00:00Z'));
    assert.equal(clock.now().toISOString(), '2026-01-01T00:00:00.000Z');
    assert.ok(Math.abs(new SystemClock().now().getTime() - Date.now()) < 1000);
  });
});
