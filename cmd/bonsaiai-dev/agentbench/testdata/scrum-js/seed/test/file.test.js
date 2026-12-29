import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import { Item } from '../src/model/item.js';
import { Product } from '../src/model/product.js';
import { Sprint } from '../src/model/sprint.js';
import { User } from '../src/model/user.js';
import { Change } from '../src/model/workflow.js';
import { loadFile, saveFile } from '../src/store/file.js';
import { MemoryStore } from '../src/store/memory.js';

function tempFile(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'scrum-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return path.join(dir, 'scrum.json');
}

describe('the JSON file', () => {
  it('holds every record and the IDs to come', (t) => {
    const file = tempFile(t);
    const st = new MemoryStore();
    st.createUser(new User({ name: 'Olivia', email: 'olivia@example.com', role: 'product_owner', createdAt: new Date('2025-03-03T09:00:00Z') }));
    const p = st.createProduct(new Product({ name: 'Shop' }));
    const it0 = st.createItem(new Item({ productId: p.id, title: 'Cart', rank: 1, labels: ['ui'] }));
    const gone = st.createItem(new Item({ productId: p.id, title: 'Gone', rank: 2 }));
    st.items.delete(gone.id);
    st.createSprint(new Sprint({ productId: p.id, name: 'S1', start: '2025-03-03', end: '2025-03-14', capacity: 20 }));
    st.addChange(new Change({ itemId: it0.id, from: 'new', to: 'ready', at: new Date('2025-03-04T10:00:00Z') }));
    saveFile(st, file);

    const back = loadFile(file);
    assert.equal(back.userByEmail('olivia@example.com').createdAt.toISOString(), '2025-03-03T09:00:00.000Z');
    assert.deepEqual(back.getItem(it0.id), st.getItem(it0.id));
    assert.equal(back.listSprints(p.id)[0].end, '2025-03-14');
    assert.deepEqual(back.changes(it0.id).map((c) => c.to), ['ready']);
    const next = back.createItem(new Item({ productId: p.id, title: 'Next' }));
    assert.equal(next.id, gone.id + 1, 'an ID is never handed out twice');
    assert.deepEqual(fs.readdirSync(path.dirname(file)), ['scrum.json']);
  });

  it('that does not exist gives an empty store', (t) => {
    const st = loadFile(tempFile(t));
    assert.deepEqual(st.listProducts(), []);
  });

  it('that is not ours is an error', (t) => {
    const file = tempFile(t);
    fs.writeFileSync(file, '{"version": 2}');
    assert.throws(() => loadFile(file), /version/);
    fs.writeFileSync(file, 'not json');
    assert.throws(() => loadFile(file), /load/);
  });
});
