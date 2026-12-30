// Calendar days, without a time of day, written as ISO 8601 dates ("2025-03-03"). Days are
// counted in UTC. A date is kept as its string: two dates compare as their strings do.

import { invalid } from './errors.js';

const DAY_MS = 24 * 60 * 60 * 1000;
const DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

/**
 * Reads a date written as YYYY-MM-DD, or returns null if s is not one (a day that does not
 * exist, like 2025-02-30, is not one either).
 * @param {string} s
 * @returns {string | null}
 */
export function parseDate(s) {
  const m = DATE_RE.exec(String(s));
  if (!m) return null;
  const t = Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  return dateOf(new Date(t)) === s ? s : null;
}

/**
 * Reads a date field of a request; "" is no date.
 * @throws {import('./errors.js').ValidationError} for anything but a date or ""
 */
export function requireDate(field, s) {
  if (s === '' || s == null) return '';
  const d = parseDate(s);
  if (d === null) {
    throw invalid(field, `invalid date "${s}", want YYYY-MM-DD`);
  }
  return d;
}

/** Returns the day (in UTC) that the instant t falls on. */
export function dateOf(t) {
  return t.toISOString().slice(0, 10);
}

/** Returns the first instant of day d. */
export function startOf(d) {
  return new Date(`${d}T00:00:00Z`);
}

/** Returns the first instant after day d: the day ends just before it. */
export function endOf(d) {
  return new Date(startOf(d).getTime() + DAY_MS);
}

/** Returns the date n days after d (before it, for a negative n). */
export function addDays(d, n) {
  return dateOf(new Date(startOf(d).getTime() + n * DAY_MS));
}

/** Returns the number of days from a to b, negative when b is earlier. */
export function daysBetween(a, b) {
  return Math.round((startOf(b).getTime() - startOf(a).getTime()) / DAY_MS);
}
