import { Action } from '../auth/roles.js';
import { invalid } from '../model/errors.js';
import { validKind } from '../model/item.js';
import { normalizeLabel } from '../model/labels.js';
import { Status, validStatus } from '../model/workflow.js';
import { allow, Part } from './part.js';

/** Limits of a page of items. */
export const DEFAULT_LIMIT = 50;
export const MAX_LIMIT = 200;

/**
 * Picks the items of a backlog to list. An empty query lists the first page of the backlog, in
 * rank order.
 * @typedef {object} ItemQuery
 * @property {string} [status] keeps the items in that status; removed items are listed only
 *   when asked for, in the order they were created
 * @property {string} [label] keeps the items that carry it
 * @property {string} [q] keeps the items whose title or description holds it, regardless of case
 * @property {number} [limit] the most items of the page (DEFAULT_LIMIT if 0)
 * @property {number} [offset] how many of the items picked come before the page
 * @property {string} [kind] keeps the items of that kind
 * @property {number} [assignee] keeps the items assigned to the user with that ID (0: any)
 */

/**
 * A page of a backlog.
 * @typedef {object} ItemPage
 * @property {import('../model/item.js').Item[]} items
 * @property {number} total the items picked, on every page
 * @property {number} limit
 * @property {number} offset
 */

/**
 * Returns a query with its defaults filled in and its text normalized.
 * @param {ItemQuery} q
 * @returns {Required<ItemQuery>}
 */
export function normalizeQuery(q) {
  const out = {
    status: q.status ?? '',
    label: normalizeLabel(q.label),
    q: String(q.q ?? '').trim().toLowerCase(),
    limit: q.limit || DEFAULT_LIMIT,
    offset: q.offset ?? 0,
    kind: q.kind ?? '',
    assignee: q.assignee ?? 0,
  };
  if (out.kind !== '' && !validKind(out.kind)) {
    throw invalid('kind', `unknown kind "${out.kind}": story, bug or chore`);
  }
  if (out.status !== '' && !validStatus(out.status)) {
    throw invalid('status', `unknown status "${out.status}"`);
  }
  if (out.limit < 0 || out.limit > MAX_LIMIT) {
    throw invalid('limit', `must be between 1 and ${MAX_LIMIT}`);
  }
  if (out.offset < 0) {
    throw invalid('offset', 'must not be negative');
  }
  return out;
}

/** Reports whether an item is one a normalized query picks. */
export function matches(q, it) {
  if (q.status !== '' && it.status !== q.status) {
    return false;
  }
  if (q.status === '' && it.status === Status.REMOVED) {
    return false;
  }
  if (q.kind !== '' && it.kind !== q.kind) {
    return false;
  }
  if (q.assignee !== 0 && it.assigneeId !== q.assignee) {
    return false;
  }
  if (q.label !== '' && !it.hasLabel(q.label)) {
    return false;
  }
  if (q.q !== '' && !it.title.toLowerCase().includes(q.q) && !it.description.toLowerCase().includes(q.q)) {
    return false;
  }
  return true;
}

/**
 * Returns the elements of xs from offset, at most limit of them. Past the end, it returns an
 * empty array.
 * @template T
 * @param {T[]} xs
 * @returns {T[]}
 */
export function page(xs, offset, limit) {
  const start = Math.min(offset, xs.length);
  return xs.slice(start, start + limit);
}

/** Lists a product's backlog. */
export class Backlog extends Part {
  /**
   * Returns a page of a product's backlog.
   * @param {ItemQuery} query
   * @returns {ItemPage}
   */
  list(actor, productId, query = {}) {
    allow(actor, Action.READ);
    const q = normalizeQuery(query);
    this.store.getProduct(productId);
    const items = q.status === Status.REMOVED
      ? this.store.listItems(productId) // in ID order
      : this.svc.ranking.ranked(productId);
    const picked = items.filter((it) => matches(q, it));
    return { items: page(picked, q.offset, q.limit), total: picked.length, limit: q.limit, offset: q.offset };
  }
}
