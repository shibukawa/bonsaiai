import { invalid } from './errors.js';
import { charCount, MAX_LABEL_LEN, MAX_LABELS } from './text.js';

const LABEL_RE = /^[a-z0-9_-]+$/;

/** Returns a label as it is stored: trimmed and in lower case. */
export function normalizeLabel(label) {
  return String(label ?? '').trim().toLowerCase();
}

/**
 * Returns labels trimmed, in lower case, without duplicates and sorted. A label is made of
 * letters, digits, '-' and '_'.
 * @param {string[]} labels
 * @returns {string[]}
 * @throws {import('./errors.js').ValidationError}
 */
export function normalizeLabels(labels) {
  const out = [];
  for (const raw of labels ?? []) {
    const l = normalizeLabel(raw);
    if (l === '') {
      throw invalid('labels', 'a label must not be empty');
    }
    if (charCount(l) > MAX_LABEL_LEN) {
      throw invalid('labels', `label "${l}" is longer than ${MAX_LABEL_LEN} characters`);
    }
    if (!LABEL_RE.test(l)) {
      throw invalid('labels', `label "${l}" may hold only letters, digits, '-' and '_'`);
    }
    if (!out.includes(l)) {
      out.push(l);
    }
  }
  if (out.length > MAX_LABELS) {
    throw invalid('labels', `at most ${MAX_LABELS} labels allowed`);
  }
  return out.sort();
}
