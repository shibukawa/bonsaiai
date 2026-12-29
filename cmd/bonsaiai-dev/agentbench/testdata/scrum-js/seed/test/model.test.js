import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { Comment } from '../src/model/comment.js';
import { ValidationError } from '../src/model/errors.js';
import { Item, validPoints } from '../src/model/item.js';
import { normalizeLabels } from '../src/model/labels.js';
import { validRole } from '../src/model/role.js';
import { Sprint } from '../src/model/sprint.js';
import { Task } from '../src/model/task.js';
import { normalizeEmail, User } from '../src/model/user.js';

/** Asserts that fn throws a ValidationError of the field. */
function throwsField(fn, field) {
  assert.throws(fn, (err) => err instanceof ValidationError && err.field === field);
}

describe('Item', () => {
  const valid = () => new Item({ title: 'Cart', kind: 'story', status: 'new', points: 3, labels: ['ui'] });

  it('validates the fields a user sets', () => {
    valid().validate();
    const cases = [
      [{ title: '  ' }, 'title'],
      [{ title: 'x'.repeat(201) }, 'title'],
      [{ description: 'x'.repeat(5001) }, 'description'],
      [{ kind: 'epic' }, 'kind'],
      [{ status: 'doing' }, 'status'],
      [{ points: 4 }, 'points'],
      [{ assigneeId: -1 }, 'assignee_id'],
      [{ labels: ['a b'] }, 'labels'],
    ];
    for (const [fields, field] of cases) {
      throwsField(() => Object.assign(valid(), fields).validate(), field);
    }
  });

  it('knows its points scale', () => {
    for (const p of [0, 1, 2, 3, 5, 8, 13, 21]) assert.ok(validPoints(p), `${p}`);
    for (const p of [4, -1, 22, 100]) assert.ok(!validPoints(p), `${p}`);
  });

  it('carries labels as they are normalized', () => {
    const it0 = new Item({ labels: ['ui', 'checkout'] });
    assert.ok(it0.hasLabel(' UI '));
    assert.ok(!it0.hasLabel('api'));
  });

  it('writes its JSON in snake case and reads it back', () => {
    const it0 = new Item({ id: 7, productId: 2, title: 'Cart', sprintId: 3, assigneeId: 4, createdAt: new Date('2025-03-03T09:00:00Z') });
    const json = JSON.parse(JSON.stringify(it0));
    assert.equal(json.product_id, 2);
    assert.equal(json.sprint_id, 3);
    assert.equal(json.created_at, '2025-03-03T09:00:00Z');
    assert.deepEqual(Item.fromJSON(json), it0);
  });
});

describe('labels', () => {
  it('are trimmed, lower case, without duplicates and sorted', () => {
    assert.deepEqual(normalizeLabels([' UI', 'api', 'ui', 'big-one', 'x_y']), ['api', 'big-one', 'ui', 'x_y']);
    assert.deepEqual(normalizeLabels([]), []);
  });

  it('are refused when empty, too long, too many or of other characters', () => {
    throwsField(() => normalizeLabels(['']), 'labels');
    throwsField(() => normalizeLabels(['x'.repeat(33)]), 'labels');
    throwsField(() => normalizeLabels(['ünïcode']), 'labels');
    throwsField(() => normalizeLabels(Array.from({ length: 11 }, (_, i) => `l${i}`)), 'labels');
  });
});

describe('User', () => {
  it('validates its name, address and role', () => {
    new User({ name: 'Dana', email: 'dana@example.com', role: 'developer' }).validate();
    const cases = [
      [{ name: '' }, 'name'],
      [{ email: '' }, 'email'],
      [{ email: 'dana' }, 'email'],
      [{ email: 'dana@example' }, 'email'],
      [{ email: '@example.com' }, 'email'],
      [{ email: 'da na@example.com' }, 'email'],
      [{ email: 'a@b@example.com' }, 'email'],
      [{ role: 'admin' }, 'role'],
    ];
    for (const [fields, field] of cases) {
      const u = new User({ name: 'Dana', email: 'dana@example.com', role: 'developer', ...fields });
      throwsField(() => u.validate(), field);
    }
  });

  it('keeps addresses in lower case', () => {
    assert.equal(normalizeEmail('  Dana@Example.COM '), 'dana@example.com');
  });

  it('has one of four roles', () => {
    for (const r of ['product_owner', 'scrum_master', 'developer', 'viewer']) assert.ok(validRole(r));
    assert.ok(!validRole('admin'));
  });
});

describe('Sprint', () => {
  const valid = () => new Sprint({ name: 'S1', start: '2025-03-03', end: '2025-03-14', capacity: 20 });

  it('validates its name, dates and capacity', () => {
    valid().validate();
    const cases = [
      [{ name: '' }, 'name'],
      [{ start: '' }, 'start'],
      [{ end: '' }, 'end'],
      [{ end: '2025-03-02' }, 'end'],
      [{ end: '2025-04-03' }, 'end'],
      [{ capacity: 0 }, 'capacity'],
      [{ state: 'over' }, 'state'],
    ];
    for (const [fields, field] of cases) {
      throwsField(() => Object.assign(valid(), fields).validate(), field);
    }
  });

  it('lasts from its start to its end', () => {
    const sp = new Sprint({ start: '2025-02-27', end: '2025-03-02' });
    assert.deepEqual(sp.days(), ['2025-02-27', '2025-02-28', '2025-03-01', '2025-03-02']);
    assert.deepEqual(new Sprint({ start: '2025-03-03', end: '2025-03-03' }).days(), ['2025-03-03']);
  });

  it('is open until it is closed', () => {
    assert.ok(new Sprint({ state: 'planned' }).open);
    assert.ok(new Sprint({ state: 'active' }).open);
    assert.ok(!new Sprint({ state: 'closed' }).open);
  });
});

describe('Task and Comment', () => {
  it('validate their fields', () => {
    new Task({ title: 'Handler', remaining: 4 }).validate();
    new Task({ title: 'Handler', done: true }).validate();
    throwsField(() => new Task({ title: '' }).validate(), 'title');
    throwsField(() => new Task({ title: 'x', remaining: 1001 }).validate(), 'remaining');
    throwsField(() => new Task({ title: 'x', remaining: -1 }).validate(), 'remaining');
    throwsField(() => new Task({ title: 'x', done: true, remaining: 2 }).validate(), 'remaining');
    new Comment({ body: 'Looks good' }).validate();
    throwsField(() => new Comment({ body: ' ' }).validate(), 'body');
  });
});
