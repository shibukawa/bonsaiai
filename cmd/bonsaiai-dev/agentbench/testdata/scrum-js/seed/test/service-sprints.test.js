import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { DAY } from '../src/clock.js';
import { ForbiddenError } from '../src/auth/roles.js';
import { Fixture, throwsConflict, throwsInvalid } from './helpers/fixture.js';

describe('planning sprints', () => {
  it('lists sprints by their start', () => {
    const f = new Fixture();
    const shop = f.product();
    const later = f.svc.sprints.create(f.master, shop.id, { name: 'Later', start: '2025-03-17', end: '2025-03-28', capacity: 10 });
    const first = f.svc.sprints.create(f.master, shop.id, { name: 'First', start: '2025-03-03', end: '2025-03-14', capacity: 10 });
    assert.deepEqual(f.svc.sprints.list(f.viewer, shop.id).map((s) => s.id), [first.id, later.id]);
    assert.throws(() => f.svc.sprints.create(f.dev, shop.id, { name: 'X' }), ForbiddenError);
    throwsInvalid(() => f.svc.sprints.create(f.master, shop.id, { name: 'X', start: '2025-03-03', end: '2025-03-14' }), 'capacity');
  });

  it('plans ready items within the capacity', () => {
    const f = new Fixture();
    const shop = f.product();
    const sp = f.sprint(shop.id, 'S1', 8);
    const a = f.readyItem(shop.id, 'A', 5);
    const b = f.readyItem(shop.id, 'B', 5);
    const fresh = f.item(shop.id, 'New', { points: 1 });
    assert.equal(f.plan(sp.id, a.id).sprintId, sp.id);
    throwsConflict(() => f.plan(sp.id, a.id));
    throwsConflict(() => f.plan(sp.id, b.id));
    throwsConflict(() => f.plan(sp.id, fresh.id));
    const other = f.product('Blog');
    throwsConflict(() => f.plan(f.sprint(other.id, 'B1', 20).id, a.id));
    assert.deepEqual(f.svc.planning.items(f.viewer, sp.id).map((it) => it.id), [a.id]);
  });

  it('takes a ready item out of its sprint, not one started', () => {
    const f = new Fixture();
    const shop = f.product();
    const sp = f.sprint(shop.id, 'S1', 20);
    const a = f.readyItem(shop.id, 'A', 5);
    const b = f.readyItem(shop.id, 'B', 3);
    f.plan(sp.id, a.id);
    f.plan(sp.id, b.id);
    f.svc.sprints.start(f.master, sp.id);
    f.status(a.id, 'in_progress');
    throwsConflict(() => f.svc.planning.remove(f.master, sp.id, a.id));
    assert.equal(f.svc.planning.remove(f.master, sp.id, b.id).sprintId, 0);
    throwsConflict(() => f.svc.planning.remove(f.master, sp.id, b.id));
  });
});

describe('the life of a sprint', () => {
  it('has one active sprint per product', () => {
    const f = new Fixture();
    const shop = f.product();
    const s1 = f.sprint(shop.id, 'S1', 10);
    const s2 = f.sprint(shop.id, 'S2', 10);
    const blog = f.sprint(f.product('Blog').id, 'B1', 10);
    assert.equal(f.svc.sprints.start(f.master, s1.id).state, 'active');
    throwsConflict(() => f.svc.sprints.start(f.master, s2.id));
    throwsConflict(() => f.svc.sprints.start(f.master, s1.id));
    f.svc.sprints.start(f.master, blog.id);
    throwsConflict(() => f.svc.sprints.close(f.master, s2.id));
    assert.throws(() => f.svc.sprints.start(f.dev, s2.id), ForbiddenError);
  });

  it('sends its unfinished item back to the top of the backlog, ready', () => {
    const f = new Fixture();
    const shop = f.product();
    const sp = f.sprint(shop.id, 'S1', 20);
    f.item(shop.id, 'Top');
    const done = f.readyItem(shop.id, 'Done', 5);
    const left = f.readyItem(shop.id, 'Left', 3);
    f.plan(sp.id, done.id);
    f.plan(sp.id, left.id);
    f.svc.sprints.start(f.master, sp.id);
    f.status(done.id, 'in_progress');
    f.status(done.id, 'done');
    f.status(left.id, 'in_progress');
    f.clock.advance(DAY);

    assert.equal(f.svc.sprints.close(f.master, sp.id).state, 'closed');
    const back = f.store.getItem(left.id);
    assert.equal(back.status, 'ready');
    assert.equal(back.sprintId, 0);
    assert.deepEqual(f.titles(shop.id), ['Left', 'Top', 'Done']);
    assert.deepEqual(f.store.changes(left.id).map((c) => c.to), ['ready', 'in_progress', 'ready']);
    assert.equal(f.store.getItem(done.id).sprintId, sp.id, 'what is done stays in the sprint');
    throwsConflict(() => f.svc.sprints.update(f.master, sp.id, { goal: 'x' }));
    throwsConflict(() => f.plan(sp.id, back.id));
  });

  it('closes with everything done and the backlog as it was', () => {
    const f = new Fixture();
    const shop = f.product();
    const sp = f.sprint(shop.id, 'S1', 20);
    f.item(shop.id, 'A');
    const b = f.readyItem(shop.id, 'B', 2);
    f.plan(sp.id, b.id);
    f.svc.sprints.start(f.master, sp.id);
    f.status(b.id, 'in_progress');
    f.status(b.id, 'done');
    f.svc.sprints.close(f.master, sp.id);
    assert.deepEqual(f.titles(shop.id), ['A', 'B']);
  });
});

describe('the workflow of an item', () => {
  it('needs an estimate to be ready and the active sprint to start', () => {
    const f = new Fixture();
    const shop = f.product();
    const story = f.item(shop.id, 'Cart');
    throwsConflict(() => f.status(story.id, 'ready'));
    f.svc.items.update(f.owner, story.id, { points: 3 });
    f.status(story.id, 'ready');
    throwsConflict(() => f.status(story.id, 'ready'));
    throwsConflict(() => f.status(story.id, 'in_progress'));
    const sp = f.sprint(shop.id, 'S1', 10);
    f.plan(sp.id, story.id);
    throwsConflict(() => f.status(story.id, 'in_progress'));
    f.svc.sprints.start(f.master, sp.id);
    f.status(story.id, 'in_progress');
    throwsConflict(() => f.status(story.id, 'new'));
    throwsInvalid(() => f.status(story.id, 'doing'), 'status');
    assert.throws(() => f.svc.workflow.change(f.viewer, story.id, 'done'), ForbiddenError);
    assert.equal(f.status(story.id, 'done').status, 'done');
  });

  it('lets only the product owner remove an item, which leaves its sprint', () => {
    const f = new Fixture();
    const shop = f.product();
    const sp = f.sprint(shop.id, 'S1', 10);
    const a = f.readyItem(shop.id, 'A', 3);
    f.plan(sp.id, a.id);
    assert.throws(() => f.svc.workflow.change(f.master, a.id, 'removed'), ForbiddenError);
    const gone = f.svc.workflow.change(f.owner, a.id, 'removed');
    assert.equal(gone.sprintId, 0);
    assert.deepEqual(f.svc.planning.items(f.viewer, sp.id), []);
    throwsConflict(() => f.svc.workflow.change(f.owner, a.id, 'removed'));
    throwsConflict(() => f.svc.workflow.change(f.owner, a.id, 'ready'));
  });
});

describe('reports of the service', () => {
  it('give the velocity of the closed sprints and the burndown of one', () => {
    const f = new Fixture();
    const shop = f.product();
    const sprints = [];
    for (const points of [8, 5]) {
      const sp = f.sprint(shop.id, `S${points}`, 20);
      const it0 = f.readyItem(shop.id, 'story', points);
      f.plan(sp.id, it0.id);
      f.svc.sprints.start(f.master, sp.id);
      f.status(it0.id, 'in_progress');
      f.clock.advance(DAY);
      f.status(it0.id, 'done');
      f.svc.sprints.close(f.master, sp.id);
      f.clock.advance(13 * DAY);
      sprints.push(sp);
    }
    assert.equal(f.svc.reports.velocity(f.viewer, shop.id, 2).mean, 6.5);
    assert.equal(f.svc.reports.velocity(f.viewer, shop.id, 1).mean, 5);
    throwsInvalid(() => f.svc.reports.velocity(f.viewer, shop.id, 21), 'sprints');

    const bd = f.svc.reports.burndown(f.viewer, sprints[0].id);
    assert.deepEqual(bd.days.slice(0, 3).map((d) => d.remaining), [8, 0, 0]);
    assert.equal(bd.days.at(-1).remaining, 0);
    const sum = f.svc.reports.summary(f.viewer, sprints[1].id);
    assert.equal(sum.percent, 100);
    assert.equal(sum.state, 'closed');
  });
});
