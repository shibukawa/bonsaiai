// Instants, as the JSON writes them: RFC 3339 in UTC, without fractions of a second when there
// are none ("2025-03-03T09:00:00Z").

/** Returns t as RFC 3339 text. */
export function formatTime(t) {
  return t.toISOString().replace('.000Z', 'Z');
}

/** Reads an instant formatTime wrote (or any date-time Date understands). */
export function parseTime(s) {
  const t = new Date(s);
  if (Number.isNaN(t.getTime())) {
    throw new Error(`invalid time "${s}"`);
  }
  return t;
}
