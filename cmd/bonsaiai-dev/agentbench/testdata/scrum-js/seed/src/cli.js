// The command that serves the backlog: the JSON API under /api and the page at /.
//
//   scrumd [--addr :8080] [--data scrum.json] [--owner owner@example.com]
//
// With --data, everything is kept in that JSON file: read at start, written after each change
// and on exit. Without it, the data lives as long as the process. A service with no users
// starts with one, a product owner whose address is --owner, to log in with.

import { parseArgs } from 'node:util';

import { streamLogger } from './api/log.js';
import { createServer } from './server.js';
import { loadFile, saveFile } from './store/file.js';
import { MemoryStore } from './store/memory.js';

/** The memory store and the file it is kept in. */
export class FileStore {
  /**
   * @param {MemoryStore} mem
   * @param {string} path "" for none
   */
  constructor(mem, path) {
    this.mem = mem;
    this.path = path;
  }

  /** Writes the store to its file, if it has one. */
  flush() {
    if (this.path) {
      saveFile(this.mem, this.path);
    }
  }

  /** Writes the store to its file, logging a failure: the change is in memory and the next save may succeed. */
  save(log) {
    try {
      this.flush();
    } catch (err) {
      log.error('save failed', { path: this.path, err: err.message });
    }
  }
}

/** Loads the store kept in path, or returns an empty one for "". */
export function openStore(path) {
  return new FileStore(path ? loadFile(path) : new MemoryStore(), path);
}

/**
 * Splits an address into a host and a port: ":8080" listens on every interface.
 * @returns {{host: string | undefined, port: number}}
 */
export function parseAddr(addr) {
  const i = addr.lastIndexOf(':');
  const port = Number(addr.slice(i + 1));
  if (i < 0 || !Number.isInteger(port) || port < 0 || port > 65535) {
    throw new Error(`invalid address "${addr}": want HOST:PORT or :PORT`);
  }
  return { host: addr.slice(0, i) || undefined, port };
}

/**
 * Runs the command with its arguments, until it is told to stop (SIGINT, SIGTERM). It
 * returns a promise of the server's end; it rejects at once for bad arguments.
 * @param {string[]} args
 */
export async function run(args) {
  const { values } = parseArgs({
    args,
    options: {
      addr: { type: 'string', default: ':8080' },
      data: { type: 'string', default: '' },
      owner: { type: 'string', default: 'owner@example.com' },
    },
    strict: true,
    allowPositionals: false,
  });
  const { host, port } = parseAddr(values.addr);
  const log = streamLogger(process.stderr);

  const db = openStore(values.data);
  const { server, service } = createServer({ store: db.mem, logger: log, onChange: () => db.save(log) });
  const { user, added } = service.users.ensureOwner('Product Owner', values.owner);
  if (added) {
    log.info('added the first user', { email: user.email, role: user.role });
    db.save(log);
  }

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, resolve);
  });
  log.info('listening', { addr: values.addr, data: values.data });

  await new Promise((resolve) => {
    const stop = () => {
      log.info('shutting down');
      server.close(() => resolve());
      server.closeIdleConnections();
    };
    process.once('SIGINT', stop);
    process.once('SIGTERM', stop);
  });
  db.flush();
}
