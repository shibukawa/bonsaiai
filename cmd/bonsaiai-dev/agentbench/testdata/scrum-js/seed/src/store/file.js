// Every record of a MemoryStore as one JSON file.

import fs from 'node:fs';
import path from 'node:path';

import { Comment } from '../model/comment.js';
import { Item } from '../model/item.js';
import { Product } from '../model/product.js';
import { Sprint } from '../model/sprint.js';
import { Task } from '../model/task.js';
import { User } from '../model/user.js';
import { Change } from '../model/workflow.js';
import { NotFoundError } from './errors.js';
import { MemoryStore } from './memory.js';

/** The version of the file format saveFile writes. */
export const SNAPSHOT_VERSION = 1;

/** Returns every record of a store, as the file holds them. */
export function snapshot(store) {
  const items = store.items.list();
  return {
    version: SNAPSHOT_VERSION,
    next_ids: store.ids.toJSON(),
    users: store.users.list(),
    products: store.products.list(),
    items,
    sprints: store.sprints.list(),
    tasks: store.tasks.list(),
    comments: store.comments.list(),
    changes: items.flatMap((it) => store.changes(it.id)),
  };
}

/** Returns a store that holds the records of a snapshot. */
export function restore(snap) {
  if (snap?.version !== SNAPSHOT_VERSION) {
    throw new Error(`snapshot version ${snap?.version}, want ${SNAPSHOT_VERSION}`);
  }
  const store = new MemoryStore();
  for (const [kind, id] of Object.entries(snap.next_ids ?? {})) {
    store.ids.atLeast(kind, id);
  }
  const load = (table, records, fromJSON) => {
    for (const o of records ?? []) {
      const r = fromJSON(o);
      table.put(r);
      store.ids.atLeast(table.kind, r.id);
    }
  };
  load(store.users, snap.users, User.fromJSON);
  load(store.products, snap.products, Product.fromJSON);
  for (const o of snap.items ?? []) {
    if (!store.products.has(o.product_id)) {
      throw new Error(`item ${o.id}: ${new NotFoundError('product', o.product_id).message}`);
    }
  }
  load(store.items, snap.items, Item.fromJSON);
  load(store.sprints, snap.sprints, Sprint.fromJSON);
  load(store.tasks, snap.tasks, Task.fromJSON);
  load(store.comments, snap.comments, Comment.fromJSON);
  for (const o of snap.changes ?? []) {
    store.addChange(Change.fromJSON(o));
  }
  return store;
}

/**
 * Writes every record of a store to file as JSON. It writes a temporary file beside it and
 * renames it, so that a reader never sees half a file.
 */
export function saveFile(store, file) {
  const tmp = path.join(path.dirname(file), `.${path.basename(file)}.${process.pid}.tmp`);
  try {
    fs.writeFileSync(tmp, JSON.stringify(snapshot(store), null, 2) + '\n');
    fs.renameSync(tmp, file);
  } catch (err) {
    fs.rmSync(tmp, { force: true });
    throw new Error(`save ${file}: ${err.message}`, { cause: err });
  }
}

/** Reads a file saveFile wrote. A file that does not exist gives an empty store. */
export function loadFile(file) {
  let text;
  try {
    text = fs.readFileSync(file, 'utf8');
  } catch (err) {
    if (err.code === 'ENOENT') {
      return new MemoryStore();
    }
    throw new Error(`load ${file}: ${err.message}`, { cause: err });
  }
  try {
    return restore(JSON.parse(text));
  } catch (err) {
    throw new Error(`load ${file}: ${err.message}`, { cause: err });
  }
}
