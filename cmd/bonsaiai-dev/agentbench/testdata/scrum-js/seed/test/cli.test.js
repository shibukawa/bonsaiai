import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import { openStore, parseAddr, run } from '../src/cli.js';
import { Product } from '../src/model/product.js';

describe('the command', () => {
  it('keeps its data in the file it is given', (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'scrumd-'));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, 'scrum.json');
    const db = openStore(file);
    db.mem.createProduct(new Product({ name: 'Shop' }));
    const errors = [];
    db.save({ info() {}, error: (msg) => errors.push(msg) });
    assert.deepEqual(errors, []);
    assert.deepEqual(openStore(file).mem.listProducts().map((p) => p.name), ['Shop']);
  });

  it('keeps its data in memory without a file', () => {
    const db = openStore('');
    db.flush();
    assert.deepEqual(db.mem.listProducts(), []);
  });

  it('reads its address', () => {
    assert.deepEqual(parseAddr(':8080'), { host: undefined, port: 8080 });
    assert.deepEqual(parseAddr('127.0.0.1:9000'), { host: '127.0.0.1', port: 9000 });
    assert.throws(() => parseAddr('8080x'));
  });

  it('refuses a flag it does not know', async () => {
    await assert.rejects(run(['--nope']));
    await assert.rejects(run(['--addr', 'nowhere']));
  });
});
