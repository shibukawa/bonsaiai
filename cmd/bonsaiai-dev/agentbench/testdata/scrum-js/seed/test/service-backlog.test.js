import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { MINUTE } from '../src/clock.js';
import { ForbiddenError } from '../src/auth/roles.js';
import { page } from '../src/service/query.js';
import { liftToTop, shift } from '../src/service/ranking.js';
import { NotFoundError } from '../src/store/errors.js';
import { Fixture, throwsConflict, throwsInvalid } from './helpers/fixture.js';

describe('creating and changing items', () => {
  it('puts a new item at the bottom, a story unless said otherwise', () => {
    const f = new Fixture();
    const shop = f.product();
    const a = f.item(shop.id, '  Cart  ');
    const b = f.item(shop.id, 'Crash', { kind: 'bug', labels: ['UI', 'ui', 'api'], assigneeId: f.dev.id });
    assert.equal(a.title, 'Cart');
    assert.equal(a.kind, 'story');
    assert.equal(a.status, 'new');
    assert.deepEqual([a.rank, b.rank], [1, 2]);
    assert.deepEqual(b.labels, ['api', 'ui']);
    assert.throws(() => f.svc.items.create(f.dev, shop.id, { title: 'x' }), ForbiddenError);
    assert.throws(() => f.item(999, 'x'), NotFoundError);
    throwsInvalid(() => f.item(shop.id, 'x', { assigneeId: f.viewer.id }), 'assignee_id');
    throwsInvalid(() => f.item(shop.id, 'x', { assigneeId: 99 }), 'assignee_id');
  });

  it('changes the fields given and keeps a ready story estimated', () => {
    const f = new Fixture();
    const shop = f.product();
    const it0 = f.item(shop.id, 'Cart', { labels: ['ui'] });
    f.clock.advance(MINUTE);
    const got = f.svc.items.update(f.owner, it0.id, { points: 5, description: 'Keep picks' });
    assert.equal(got.points, 5);
    assert.deepEqual(got.labels, ['ui']);
    assert.ok(got.updatedAt > got.createdAt);
    f.status(it0.id, 'ready');
    throwsConflict(() => f.svc.items.update(f.owner, it0.id, { points: 0 }));
    const bug = f.item(shop.id, 'Bug', { kind: 'bug' });
    assert.equal(f.status(bug.id, 'ready').status, 'ready', 'a bug may be ready without an estimate');
  });

  it('keeps a sprint within its capacity when points grow', () => {
    const f = new Fixture();
    const shop = f.product();
    const sp = f.sprint(shop.id, 'S1', 10);
    const a = f.readyItem(shop.id, 'A', 5);
    const b = f.readyItem(shop.id, 'B', 3);
    f.plan(sp.id, a.id);
    f.plan(sp.id, b.id);
    throwsConflict(() => f.svc.items.update(f.owner, a.id, { points: 8 }));
    assert.equal(f.svc.items.update(f.owner, a.id, { points: 2 }).points, 2);
  });

  it('removes an item, which leaves the ranking', () => {
    const f = new Fixture();
    const shop = f.product();
    const a = f.item(shop.id, 'A');
    f.item(shop.id, 'B');
    f.item(shop.id, 'C');
    const removed = f.svc.items.delete(f.owner, a.id);
    assert.equal(removed.status, 'removed');
    assert.equal(removed.rank, 0);
    assert.deepEqual(f.svc.ranking.ranked(shop.id).map((it) => [it.title, it.rank]), [['B', 1], ['C', 2]]);
    throwsConflict(() => f.svc.items.update(f.owner, a.id, { title: 'Again' }));
    assert.throws(() => f.svc.items.delete(f.master, a.id), ForbiddenError);
  });
});

describe('ranking the backlog', () => {
  it('moves an item up past the others', () => {
    const f = new Fixture();
    const shop = f.product();
    const ids = Object.fromEntries(['A', 'B', 'C', 'D', 'E'].map((t) => [t, f.item(shop.id, t).id]));
    assert.equal(f.svc.ranking.move(f.owner, ids.D, 2).rank, 2);
    assert.deepEqual(f.titles(shop.id), ['A', 'D', 'B', 'C', 'E']);
    f.svc.ranking.move(f.owner, ids.E, 1);
    assert.deepEqual(f.titles(shop.id), ['E', 'A', 'D', 'B', 'C']);
    assert.deepEqual(f.svc.ranking.ranked(shop.id).map((it) => it.rank), [1, 2, 3, 4, 5]);
    assert.equal(f.svc.ranking.move(f.owner, ids.E, 1).rank, 1, 'a move to its own place changes nothing');
  });


  it('ranks each product on its own', () => {
    const f = new Fixture();
    const shop = f.product('Shop');
    const blog = f.product('Blog');
    f.item(shop.id, 'A');
    assert.equal(f.item(blog.id, 'Posts').rank, 1);
    assert.equal(f.item(shop.id, 'B').rank, 2);
  });

  it('shifts the items between, and lifts items to the top', () => {
    const items = ['A', 'B', 'C'].map((title, i) => ({ title, rank: i + 1 }));
    const changed = shift(items, 3, 1);
    assert.deepEqual(changed.map((it) => it.title), ['A', 'B', 'C']);
    assert.deepEqual(items.map((it) => it.rank), [2, 3, 1]);

    const ranked = ['A', 'B', 'C', 'D'].map((title, i) => ({ title, rank: i + 1 }));
    const lifted = liftToTop(ranked, (it) => it.title === 'C');
    assert.deepEqual(lifted.map((it) => [it.title, it.rank]), [['C', 1], ['A', 2], ['B', 3], ['D', 4]]);
  });
});

describe('listing the backlog', () => {
  it('picks by status, label and text, in rank order', () => {
    const f = new Fixture();
    const shop = f.product();
    const cart = f.item(shop.id, 'Cart', { labels: ['ui'] });
    const pay = f.item(shop.id, 'Payment', { points: 5, description: 'Cards FIRST' });
    const search = f.item(shop.id, 'Search', { labels: ['ui'] });
    const gone = f.item(shop.id, 'Gone');
    f.status(pay.id, 'ready');
    f.svc.items.delete(f.owner, gone.id);
    f.svc.ranking.move(f.owner, search.id, 1);

    const ids = (q) => f.svc.backlog.list(f.viewer, shop.id, q).items.map((it) => it.id);
    assert.deepEqual(ids({}), [search.id, cart.id, pay.id]);
    assert.deepEqual(ids({ status: 'ready' }), [pay.id]);
    assert.deepEqual(ids({ label: ' UI ' }), [search.id, cart.id]);
    assert.deepEqual(ids({ q: 'first' }), [pay.id]);
    assert.deepEqual(ids({ status: 'removed' }), [gone.id]);
  });

  it('pages what it picks', () => {
    const f = new Fixture();
    const shop = f.product();
    for (const t of ['A', 'B', 'C', 'D', 'E']) f.item(shop.id, t);
    const p = f.svc.backlog.list(f.viewer, shop.id, { limit: 2, offset: 1 });
    assert.deepEqual(p.items.map((it) => it.title), ['B', 'C']);
    assert.deepEqual([p.total, p.limit, p.offset], [5, 2, 1]);
    assert.equal(f.svc.backlog.list(f.viewer, shop.id, {}).limit, 50);
    assert.deepEqual(f.svc.backlog.list(f.viewer, shop.id, { offset: 4 }).items.map((it) => it.title), ['E']);
    assert.deepEqual(page([], 3, 10), []);
    assert.deepEqual(page([1, 2, 3, 4], 1, 2), [2, 3]);
  });
});
