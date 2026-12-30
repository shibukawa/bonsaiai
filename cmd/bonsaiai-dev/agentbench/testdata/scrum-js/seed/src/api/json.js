import { invalid } from '../model/errors.js';
import { badRequest } from './errors.js';

/** The largest request body read, in bytes. */
export const MAX_BODY = 1 << 20;

/** Reads the whole body of a request as text. */
export async function readBody(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY) {
      throw badRequest(`the request body is larger than ${MAX_BODY} bytes`);
    }
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

/**
 * The type of each field a request body may have: "string", "int", "bool" or "string[]".
 * @typedef {Record<string, 'string' | 'int' | 'bool' | 'string[]'>} Fields
 */

const checks = {
  string: (v) => typeof v === 'string',
  int: (v) => Number.isInteger(v),
  bool: (v) => typeof v === 'boolean',
  'string[]': (v) => Array.isArray(v) && v.every((s) => typeof s === 'string'),
};

const typeNames = {
  string: 'a string',
  int: 'a whole number',
  bool: 'true or false',
  'string[]': 'a list of strings',
};

/**
 * Reads the JSON body of a request: an object whose fields are among those given, each of its
 * type. A field that is absent or null is left out of the result. Invalid JSON, a body that is
 * not one object and an unknown field are 400; a value of the wrong type is a 422 of its
 * field.
 * @param {import('node:http').IncomingMessage} req
 * @param {Fields} fields
 * @returns {Promise<Record<string, any>>}
 */
export async function decode(req, fields) {
  const text = await readBody(req);
  if (text.trim() === '') {
    throw badRequest('the request has no body: a JSON object is expected');
  }
  let value;
  try {
    value = JSON.parse(text);
  } catch (err) {
    throw badRequest(`invalid JSON: ${err.message}`);
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw badRequest('invalid JSON: an object is expected');
  }
  const out = {};
  for (const [name, v] of Object.entries(value)) {
    const type = fields[name];
    if (!type) {
      throw badRequest(`invalid JSON: unknown field "${name}"`);
    }
    if (v === null) {
      continue;
    }
    if (!checks[type](v)) {
      throw invalid(name, `must be ${typeNames[type]}, not ${JSON.stringify(v)}`);
    }
    out[name] = v;
  }
  return out;
}

/** Writes value as the JSON body of a response. */
export function writeJSON(res, status, value) {
  const body = JSON.stringify(value, null, 2) + '\n';
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

/** Writes an empty 204 response. */
export function noContent(res) {
  res.writeHead(204);
  res.end();
}
