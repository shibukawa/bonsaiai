import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { canTransition, isOpen, STATUSES } from '../src/model/workflow.js';

describe('the workflow', () => {
  it('allows the moves of the board and removal', () => {
    const allowed = [
      ['new', 'ready'],
      ['ready', 'in_progress'],
      ['in_progress', 'done'],
      ['done', 'in_progress'],
      ['new', 'removed'],
      ['ready', 'removed'],
      ['in_progress', 'removed'],
      ['done', 'removed'],
    ];
    for (const from of STATUSES) {
      for (const to of STATUSES) {
        const want = allowed.some(([f, t]) => f === from && t === to);
        assert.equal(canTransition(from, to), want, `${from} to ${to}`);
      }
    }
    assert.ok(!canTransition('new', 'doing'));
    assert.ok(!canTransition('doing', 'new'));
  });

  it('knows which statuses still have work', () => {
    assert.deepEqual(STATUSES.filter(isOpen), ['new', 'ready', 'in_progress']);
  });
});
