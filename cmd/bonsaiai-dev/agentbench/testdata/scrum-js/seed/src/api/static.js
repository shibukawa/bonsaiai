// The page the service serves at /: plain HTML, CSS and JavaScript that talk to the API.

import fs from 'node:fs';

const WEB_DIR = new URL('../../web/', import.meta.url);

/** The files of the page, by the path they are served at, with their types. */
const files = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/index.html': ['index.html', 'text/html; charset=utf-8'],
  '/app.js': ['app.js', 'text/javascript; charset=utf-8'],
  '/style.css': ['style.css', 'text/css; charset=utf-8'],
};

/**
 * Serves a file of the page, or 404 for a path that is none.
 * @param {import('node:http').IncomingMessage} req
 * @param {import('node:http').ServerResponse} res
 * @param {string} pathname
 */
export function serveStatic(req, res, pathname) {
  const file = files[pathname];
  if (!file || (req.method !== 'GET' && req.method !== 'HEAD')) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('404 page not found\n');
    return;
  }
  const [name, type] = file;
  const body = fs.readFileSync(new URL(name, WEB_DIR));
  res.writeHead(200, { 'Content-Type': type, 'Content-Length': body.length });
  res.end(req.method === 'HEAD' ? undefined : body);
}
