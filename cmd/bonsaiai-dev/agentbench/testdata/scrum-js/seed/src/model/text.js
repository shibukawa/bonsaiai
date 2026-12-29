import { invalid } from './errors.js';

/** Limits on the lengths of text fields, in characters. */
export const MAX_NAME_LEN = 100;
export const MAX_TITLE_LEN = 200;
export const MAX_DESCRIPTION_LEN = 5000;
export const MAX_COMMENT_LEN = 2000;
export const MAX_LABEL_LEN = 32;
export const MAX_LABELS = 10;

/** Returns the number of characters (code points) of s. */
export function charCount(s) {
  return [...s].length;
}

/**
 * Checks that s, once trimmed, is between 1 and max characters long.
 * @throws {import('./errors.js').ValidationError}
 */
export function requireText(field, s, max) {
  const t = String(s ?? '').trim();
  if (t === '') {
    throw invalid(field, 'is required');
  }
  limitText(field, t, max);
}

/**
 * Checks that s is at most max characters long.
 * @throws {import('./errors.js').ValidationError}
 */
export function limitText(field, s, max) {
  const n = charCount(String(s ?? ''));
  if (n > max) {
    throw invalid(field, `is ${n} characters long, at most ${max} allowed`);
  }
}
