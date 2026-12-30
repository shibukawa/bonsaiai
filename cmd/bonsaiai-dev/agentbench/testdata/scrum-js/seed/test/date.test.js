import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { addDays, dateOf, daysBetween, endOf, parseDate, requireDate, startOf } from '../src/model/date.js';
import { ValidationError } from '../src/model/errors.js';
import { formatTime, parseTime } from '../src/model/time.js';

describe('dates', () => {
  it('are read as YYYY-MM-DD', () => {
    assert.equal(parseDate('2025-03-03'), '2025-03-03');
    assert.equal(parseDate('2024-02-29'), '2024-02-29');
    for (const s of ['2025-3-3', '03/03/2025', '2025-02-29', '2025-13-01', 'soon', '']) {
      assert.equal(parseDate(s), null, s);
    }
    assert.equal(requireDate('start', ''), '');
    assert.throws(() => requireDate('start', 'soon'), (err) => err instanceof ValidationError && err.field === 'start');
  });

  it('count days across months and years', () => {
    assert.equal(addDays('2025-02-27', 2), '2025-03-01');
    assert.equal(addDays('2024-12-31', 1), '2025-01-01');
    assert.equal(addDays('2025-03-01', -1), '2025-02-28');
    assert.equal(daysBetween('2025-03-03', '2025-03-14'), 11);
    assert.equal(daysBetween('2025-03-14', '2025-03-03'), -11);
  });

  it('are days in UTC', () => {
    assert.equal(dateOf(new Date('2025-03-03T23:30:00-05:00')), '2025-03-04');
    assert.equal(startOf('2025-03-03').toISOString(), '2025-03-03T00:00:00.000Z');
    assert.equal(endOf('2025-03-03').toISOString(), '2025-03-04T00:00:00.000Z');
  });
});

describe('times', () => {
  it('are written as RFC 3339 in UTC', () => {
    assert.equal(formatTime(new Date('2025-03-03T09:00:00Z')), '2025-03-03T09:00:00Z');
    assert.equal(formatTime(new Date('2025-03-03T09:00:00.250Z')), '2025-03-03T09:00:00.250Z');
    assert.equal(parseTime('2025-03-03T09:00:00Z').getTime(), Date.UTC(2025, 2, 3, 9));
    assert.throws(() => parseTime('yesterday'));
  });
});
