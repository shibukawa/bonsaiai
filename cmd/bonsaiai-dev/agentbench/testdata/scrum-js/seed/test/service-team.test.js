import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { ForbiddenError } from '../src/auth/roles.js';
import { UnknownUserError } from '../src/service/errors.js';
import { Service } from '../src/service/service.js';
import { DuplicateError, NotFoundError } from '../src/store/errors.js';
import { MemoryStore } from '../src/store/memory.js';
import { Fixture, throwsConflict, throwsInvalid } from './helpers/fixture.js';

describe('the team', () => {
  it('starts with a product owner, once', () => {
    const svc = new Service(new MemoryStore());
    const first = svc.users.ensureOwner('Olivia', 'Olivia@Example.com');
    assert.equal(first.added, true);
    assert.equal(first.user.role, 'product_owner');
    assert.equal(first.user.email, 'olivia@example.com');
    const again = svc.users.ensureOwner('Other', 'other@example.com');
    assert.equal(again.added, false);
    assert.equal(again.user.id, first.user.id);
  });

  it('logs in by address', () => {
    const f = new Fixture();
    assert.equal(f.svc.users.login('DANA@example.com').id, f.dev.id);
    assert.throws(() => f.svc.users.login('nobody@example.com'), UnknownUserError);
  });

  it('grows by the product owner alone', () => {
    const f = new Fixture();
    const nia = { name: 'Nia', email: 'nia@example.com', role: 'developer' };
    assert.equal(f.svc.users.create(f.owner, nia).role, 'developer');
    assert.throws(() => f.svc.users.create(f.owner, nia), DuplicateError);
    assert.throws(() => f.svc.users.create(f.master, { ...nia, email: 'x@example.com' }), ForbiddenError);
    throwsInvalid(() => f.svc.users.create(f.owner, { ...nia, email: 'nia' }), 'email');
    assert.equal(f.svc.users.list(f.viewer).length, 5);
  });
});

describe('tasks of an item', () => {
  it('count hours until they are done', () => {
    const f = new Fixture();
    const it0 = f.item(f.product().id, 'Cart');
    const t = f.svc.tasks.create(f.dev, it0.id, { title: ' Handler ', remaining: 4 });
    assert.equal(t.title, 'Handler');
    assert.equal(f.svc.tasks.update(f.dev, t.id, { remaining: 2 }).remaining, 2);
    const done = f.svc.tasks.update(f.dev, t.id, { done: true });
    assert.equal(done.remaining, 0);
    throwsInvalid(() => f.svc.tasks.update(f.dev, t.id, { done: true, remaining: 1 }), 'remaining');
    assert.equal(f.svc.tasks.update(f.dev, t.id, { done: false, remaining: 1 }).remaining, 1);
    assert.throws(() => f.svc.tasks.create(f.viewer, it0.id, { title: 'x' }), ForbiddenError);
    assert.deepEqual(f.svc.tasks.list(f.viewer, it0.id).map((x) => x.id), [t.id]);
    f.svc.tasks.delete(f.dev, t.id);
    assert.throws(() => f.svc.tasks.delete(f.dev, t.id), NotFoundError);
    assert.throws(() => f.svc.tasks.list(f.viewer, 999), NotFoundError);
  });
});

describe('comments of an item', () => {
  it('are kept in order, with their author', () => {
    const f = new Fixture();
    const it0 = f.item(f.product().id, 'Cart');
    const c = f.svc.comments.add(f.dev, it0.id, '  First  ');
    assert.equal(c.body, 'First');
    assert.equal(c.authorId, f.dev.id);
    f.svc.comments.add(f.master, it0.id, 'Second');
    assert.deepEqual(f.svc.comments.list(f.viewer, it0.id).map((x) => x.body), ['First', 'Second']);
    throwsInvalid(() => f.svc.comments.add(f.dev, it0.id, '   '), 'body');
    f.svc.items.delete(f.owner, it0.id);
    throwsConflict(() => f.svc.comments.add(f.dev, it0.id, 'Late'));
  });
});
