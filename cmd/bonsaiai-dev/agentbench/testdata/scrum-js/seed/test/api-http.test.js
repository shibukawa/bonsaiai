import assert from 'node:assert/strict';
import http from 'node:http';
import { describe, it } from 'node:test';

import { describe as describeError, HttpError } from '../src/api/errors.js';
import { logRequests, recoverErrors } from '../src/api/middleware.js';
import { ForbiddenError } from '../src/auth/roles.js';
import { ValidationError } from '../src/model/errors.js';
import { ConflictError, UnknownUserError } from '../src/service/errors.js';
import { DuplicateError, NotFoundError } from '../src/store/errors.js';
import { newTestServer, viewer, wantError, wantStatus } from './helpers/server.js';

/** Serves a handler for one request and returns the reply's status and body. */
async function serveOnce(handler, path) {
  const server = http.createServer((req, res) => void handler(req, res));
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    const res = await fetch(`http://127.0.0.1:${server.address().port}${path}`);
    return { status: res.status, text: await res.text() };
  } finally {
    server.closeAllConnections();
    server.close();
  }
}

/** A logger that keeps its lines. */
function memoryLogger() {
  const lines = [];
  const line = (level) => (msg, fields = {}) =>
    lines.push([`level=${level}`, `msg=${msg}`, ...Object.entries(fields).map(([k, v]) => `${k}=${v}`)].join(' '));
  return { lines, info: line('INFO'), error: line('ERROR') };
}

describe('middleware', () => {
  it('turns an error that escapes into a 500 and logs it', async () => {
    const log = memoryLogger();
    const r = await serveOnce(recoverErrors(log, async () => {
      throw new Error('boom');
    }), '/api/me');
    assert.equal(r.status, 500);
    assert.equal(JSON.parse(r.text).error.code, 'internal');
    assert.match(log.lines.join('\n'), /boom/);
  });

  it('logs each request with its status', async () => {
    const log = memoryLogger();
    await serveOnce(logRequests(log, async (req, res) => {
      res.writeHead(418);
      res.end();
    }), '/api/tea');
    assert.match(log.lines[0], /status=418/);
    assert.match(log.lines[0], /path=\/api\/tea/);
  });
});

describe('errors', () => {
  it('map to a status and a code', () => {
    const cases = [
      [new HttpError(400, 'bad_request', 'x'), 400, 'bad_request'],
      [new UnknownUserError(), 401, 'unauthorized'],
      [new ForbiddenError('no'), 403, 'forbidden'],
      [new NotFoundError('item', 1), 404, 'not_found'],
      [new DuplicateError('user'), 409, 'conflict'],
      [new ConflictError('no'), 409, 'conflict'],
      [new ValidationError('title', 'is required'), 422, 'invalid'],
      [new Error('disk full'), 500, 'internal'],
    ];
    for (const [err, status, code] of cases) {
      const [s, body] = describeError(err);
      assert.equal(s, status, err.message);
      assert.equal(body.error.code, code, err.message);
    }
    assert.equal(describeError(new ValidationError('title', 'is required'))[1].error.field, 'title');
    assert.equal(describeError(new Error('disk full'))[1].error.message, 'internal error');
  });
});

describe('routes', () => {
  it('answer 404 for what the API does not have', async (t) => {
    const ts = await newTestServer(t);
    wantError(await ts.as(viewer, 'GET', '/api/nothing'), 404, 'not_found');
    wantError(await ts.as(viewer, 'PUT', '/api/products'), 404, 'not_found');
    wantError(await ts.do('', 'GET', '/api/nothing'), 404, 'not_found');
  });

  it('serve the page and its files', async (t) => {
    const ts = await newTestServer(t);
    const files = [
      ['/', 'text/html', '<script src="app.js">'],
      ['/app.js', 'javascript', 'async function api('],
      ['/style.css', 'text/css', '.backlog'],
    ];
    for (const [path, type, holds] of files) {
      const r = await ts.do('', 'GET', path);
      wantStatus(r, 200);
      assert.match(r.headers.get('content-type'), new RegExp(type));
      assert.ok(r.text.includes(holds), `${path} does not hold ${holds}`);
    }
    wantStatus(await ts.do('', 'GET', '/missing.js'), 404);
  });
});
