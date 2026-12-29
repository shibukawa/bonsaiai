import { invalid } from '../model/errors.js';
import { notFound } from './errors.js';

/**
 * Returns the ID in a path parameter. An ID that is not a positive number names no record: it
 * is a 404.
 * @param {Record<string, string>} params
 * @param {string} name
 */
export function pathId(params, name) {
  const s = params[name] ?? '';
  const id = /^\d+$/.test(s) ? Number(s) : 0;
  if (!Number.isSafeInteger(id) || id <= 0) {
    throw notFound(`"${s}" is not an ID`);
  }
  return id;
}

/**
 * Returns the integer in a query parameter, 0 if it is absent.
 * @param {URLSearchParams} query
 * @param {string} name
 */
export function queryInt(query, name) {
  const s = query.get(name) ?? '';
  if (s === '') {
    return 0;
  }
  if (!/^[-+]?\d+$/.test(s)) {
    throw invalid(name, `"${s}" is not a number`);
  }
  return Number(s);
}
