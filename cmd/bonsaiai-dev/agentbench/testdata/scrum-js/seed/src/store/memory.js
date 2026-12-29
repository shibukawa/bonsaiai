// The service's records, kept in memory. Create methods give a record its ID and return it as
// stored; lists are in ID order unless a method says otherwise. Every record returned is a
// copy, which the caller may change freely: a change is kept once it is passed back to an
// update method.

import { normalizeEmail } from '../model/user.js';
import { Change } from '../model/workflow.js';
import { DuplicateError, NotFoundError } from './errors.js';
import { Sequence } from './ids.js';
import { Table } from './table.js';

export class MemoryStore {
  constructor() {
    this.ids = new Sequence();
    /** @type {Table<import('../model/user.js').User>} */
    this.users = new Table('user');
    /** @type {Table<import('../model/product.js').Product>} */
    this.products = new Table('product');
    /** @type {Table<import('../model/item.js').Item>} */
    this.items = new Table('item');
    /** @type {Table<import('../model/sprint.js').Sprint>} */
    this.sprints = new Table('sprint');
    /** @type {Table<import('../model/task.js').Task>} */
    this.tasks = new Table('task');
    /** @type {Table<import('../model/comment.js').Comment>} */
    this.comments = new Table('comment');
    /** @type {Map<number, Change[]>} the history of each item's status */
    this.history = new Map();
  }

  /** Gives a new record its ID, stores it and returns it as stored. */
  #insert(table, record) {
    const r = record.clone();
    r.id = this.ids.next(table.kind);
    table.put(r);
    return r.clone();
  }

  // Users.

  /** Stores a new user. Two users may not have the same email address. */
  createUser(u) {
    const email = normalizeEmail(u.email);
    if (this.users.list((other) => other.email === email).length > 0) {
      throw new DuplicateError(`user with email ${email}`);
    }
    const copy = u.clone();
    copy.email = email;
    return this.#insert(this.users, copy);
  }

  getUser(id) {
    return this.users.get(id);
  }

  /** Returns the user with the address, compared as normalizeEmail writes it. */
  userByEmail(email) {
    const e = normalizeEmail(email);
    const [u] = this.users.list((u) => u.email === e);
    if (!u) {
      throw new NotFoundError('user with email', e);
    }
    return u;
  }

  listUsers() {
    return this.users.list();
  }

  // Products.

  createProduct(p) {
    return this.#insert(this.products, p);
  }

  getProduct(id) {
    return this.products.get(id);
  }

  listProducts() {
    return this.products.list();
  }

  updateProduct(p) {
    this.products.mustHave(p.id);
    this.products.put(p);
  }

  /** Deletes a product and everything of it: items, sprints, tasks, comments and history. */
  deleteProduct(id) {
    this.products.mustHave(id);
    for (const it of this.items.list((it) => it.productId === id)) {
      this.tasks.deleteWhere((t) => t.itemId === it.id);
      this.comments.deleteWhere((c) => c.itemId === it.id);
      this.history.delete(it.id);
      this.items.delete(it.id);
    }
    this.sprints.deleteWhere((s) => s.productId === id);
    this.products.delete(id);
  }

  // Items.

  createItem(it) {
    this.products.mustHave(it.productId);
    return this.#insert(this.items, it);
  }

  getItem(id) {
    return this.items.get(id);
  }

  /** Returns the items of a product. */
  listItems(productId) {
    return this.items.list((it) => it.productId === productId);
  }

  updateItem(it) {
    this.updateItems([it]);
  }

  /** Stores several items at once: all of them, or none if one is missing. */
  updateItems(items) {
    for (const it of items) {
      this.items.mustHave(it.id);
    }
    for (const it of items) {
      this.items.put(it);
    }
  }

  /** Appends a change to its item's history. */
  addChange(c) {
    this.items.mustHave(c.itemId);
    const list = this.history.get(c.itemId) ?? [];
    list.push(new Change(c));
    this.history.set(c.itemId, list);
  }

  /** Returns an item's history, in the order the changes were added. */
  changes(itemId) {
    return (this.history.get(itemId) ?? []).map((c) => new Change(c));
  }

  // Sprints.

  createSprint(s) {
    this.products.mustHave(s.productId);
    return this.#insert(this.sprints, s);
  }

  getSprint(id) {
    return this.sprints.get(id);
  }

  /** Returns the sprints of a product. */
  listSprints(productId) {
    return this.sprints.list((s) => s.productId === productId);
  }

  updateSprint(s) {
    this.sprints.mustHave(s.id);
    this.sprints.put(s);
  }

  // Tasks.

  createTask(t) {
    this.items.mustHave(t.itemId);
    return this.#insert(this.tasks, t);
  }

  getTask(id) {
    return this.tasks.get(id);
  }

  /** Returns the tasks of an item. */
  listTasks(itemId) {
    return this.tasks.list((t) => t.itemId === itemId);
  }

  updateTask(t) {
    this.tasks.mustHave(t.id);
    this.tasks.put(t);
  }

  deleteTask(id) {
    this.tasks.mustHave(id);
    this.tasks.delete(id);
  }

  // Comments.

  createComment(c) {
    this.items.mustHave(c.itemId);
    return this.#insert(this.comments, c);
  }

  /** Returns the comments of an item, oldest first (IDs grow with time). */
  listComments(itemId) {
    return this.comments.list((c) => c.itemId === itemId);
  }
}
