import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { Comment } from '../src/model/comment.js';
import { Item } from '../src/model/item.js';
import { Product } from '../src/model/product.js';
import { Sprint } from '../src/model/sprint.js';
import { Task } from '../src/model/task.js';
import { User } from '../src/model/user.js';
import { Change } from '../src/model/workflow.js';
import { DuplicateError, NotFoundError } from '../src/store/errors.js';
import { MemoryStore } from '../src/store/memory.js';

/** Returns a store with a product and two items of it. */
function withItems() {
  const st = new MemoryStore();
  const p = st.createProduct(new Product({ name: 'Shop' }));
  const a = st.createItem(new Item({ productId: p.id, title: 'A', rank: 1, labels: ['ui'] }));
  const b = st.createItem(new Item({ productId: p.id, title: 'B', rank: 2 }));
  return { st, p, a, b };
}

describe('the memory store', () => {
  it('keeps users by ID and by address', () => {
    const st = new MemoryStore();
    const dana = st.createUser(new User({ name: 'Dana', email: 'Dana@Example.com', role: 'developer' }));
    assert.equal(dana.id, 1);
    assert.equal(dana.email, 'dana@example.com');
    assert.equal(st.userByEmail(' DANA@example.com').id, dana.id);
    assert.equal(st.getUser(dana.id).name, 'Dana');
    assert.throws(() => st.createUser(new User({ name: 'Other', email: 'dana@example.com' })), DuplicateError);
    assert.throws(() => st.getUser(99), NotFoundError);
    assert.throws(() => st.userByEmail('nobody@example.com'), NotFoundError);
    assert.equal(st.listUsers().length, 1);
  });

  it('hands out copies', () => {
    const { st, a } = withItems();
    const got = st.getItem(a.id);
    got.title = 'Changed';
    got.labels.push('api');
    assert.equal(st.getItem(a.id).title, 'A');
    assert.deepEqual(st.getItem(a.id).labels, ['ui']);
    st.updateItem(got);
    assert.equal(st.getItem(a.id).title, 'Changed');
  });

  it('lists the items of a product in ID order', () => {
    const { st, p, a, b } = withItems();
    const other = st.createProduct(new Product({ name: 'Blog' }));
    st.createItem(new Item({ productId: other.id, title: 'Posts' }));
    assert.deepEqual(st.listItems(p.id).map((it) => it.id), [a.id, b.id]);
    assert.throws(() => st.createItem(new Item({ productId: 99, title: 'x' })), NotFoundError);
  });

  it('updates several items all or nothing', () => {
    const { st, a } = withItems();
    const changed = st.getItem(a.id);
    changed.rank = 5;
    assert.throws(() => st.updateItems([changed, new Item({ id: 99 })]), NotFoundError);
    assert.equal(st.getItem(a.id).rank, 1);
  });

  it('deletes a product with everything of it', () => {
    const { st, p, a, b } = withItems();
    const sp = st.createSprint(new Sprint({ productId: p.id, name: 'S1' }));
    const task = st.createTask(new Task({ itemId: a.id, title: 'T' }));
    st.createComment(new Comment({ itemId: b.id, body: 'C' }));
    st.addChange(new Change({ itemId: a.id, from: 'new', to: 'ready', at: new Date() }));
    st.deleteProduct(p.id);
    assert.throws(() => st.getProduct(p.id), NotFoundError);
    assert.throws(() => st.getItem(a.id), NotFoundError);
    assert.throws(() => st.getSprint(sp.id), NotFoundError);
    assert.throws(() => st.getTask(task.id), NotFoundError);
    assert.deepEqual(st.listComments(b.id), []);
    assert.deepEqual(st.changes(a.id), []);
    assert.throws(() => st.deleteProduct(p.id), NotFoundError);
  });

  it('keeps tasks, comments and the history of an item', () => {
    const { st, a } = withItems();
    const t1 = st.createTask(new Task({ itemId: a.id, title: 'One', remaining: 2 }));
    st.createTask(new Task({ itemId: a.id, title: 'Two' }));
    t1.done = true;
    t1.remaining = 0;
    st.updateTask(t1);
    assert.deepEqual(st.listTasks(a.id).map((t) => [t.title, t.done]), [['One', true], ['Two', false]]);
    st.deleteTask(t1.id);
    assert.throws(() => st.deleteTask(t1.id), NotFoundError);
    assert.throws(() => st.createTask(new Task({ itemId: 99, title: 'x' })), NotFoundError);

    st.createComment(new Comment({ itemId: a.id, body: 'first' }));
    st.createComment(new Comment({ itemId: a.id, body: 'second' }));
    assert.deepEqual(st.listComments(a.id).map((c) => c.body), ['first', 'second']);

    st.addChange(new Change({ itemId: a.id, from: 'new', to: 'ready', at: new Date(1) }));
    st.addChange(new Change({ itemId: a.id, from: 'ready', to: 'in_progress', at: new Date(2) }));
    assert.deepEqual(st.changes(a.id).map((c) => c.to), ['ready', 'in_progress']);
    assert.throws(() => st.addChange(new Change({ itemId: 99, from: 'new', to: 'ready', at: new Date() })), NotFoundError);
  });

  it('keeps the sprints of each product', () => {
    const { st, p } = withItems();
    const s1 = st.createSprint(new Sprint({ productId: p.id, name: 'S1' }));
    const s2 = st.createSprint(new Sprint({ productId: p.id, name: 'S2' }));
    s1.state = 'active';
    st.updateSprint(s1);
    assert.deepEqual(st.listSprints(p.id).map((s) => [s.id, s.state]), [[s1.id, 'active'], [s2.id, 'planned']]);
    assert.throws(() => st.updateSprint(new Sprint({ id: 99 })), NotFoundError);
    assert.throws(() => st.createSprint(new Sprint({ productId: 99 })), NotFoundError);
  });
});
