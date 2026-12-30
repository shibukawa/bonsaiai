import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { Item } from '../src/model/item.js';
import { Sprint } from '../src/model/sprint.js';
import { Task } from '../src/model/task.js';
import { Change } from '../src/model/workflow.js';
import { computeBurndown, doneBy } from '../src/report/burndown.js';
import { committedPoints, donePoints, round2 } from '../src/report/points.js';
import { summarize } from '../src/report/summary.js';
import { computeVelocity } from '../src/report/velocity.js';

const at = (s) => new Date(s);
const change = (itemId, from, to, when) => new Change({ itemId, from, to, at: at(when) });

describe('points', () => {
  it('count the items of a sprint, not those removed', () => {
    const items = [
      new Item({ id: 1, sprintId: 1, points: 5, status: 'done' }),
      new Item({ id: 2, sprintId: 1, points: 3, status: 'in_progress' }),
      new Item({ id: 3, sprintId: 1, points: 8, status: 'removed' }),
      new Item({ id: 4, sprintId: 2, points: 13, status: 'done' }),
    ];
    assert.equal(committedPoints(items, 1), 8);
    assert.equal(donePoints(items, 1), 5);
    assert.equal(round2(26 / 3), 8.67);
  });
});

describe('the burndown', () => {
  const sprint = new Sprint({ id: 1, start: '2025-03-03', end: '2025-03-07', capacity: 20 });
  const items = [
    new Item({ id: 1, sprintId: 1, points: 8, status: 'done' }),
    new Item({ id: 2, sprintId: 1, points: 5, status: 'done' }),
    new Item({ id: 3, sprintId: 1, points: 3, status: 'in_progress' }),
  ];
  const history = new Map([
    [1, [change(1, 'ready', 'in_progress', '2025-03-03T09:00:00Z'), change(1, 'in_progress', 'done', '2025-03-04T15:00:00Z')]],
    [2, [change(2, 'ready', 'in_progress', '2025-03-04T09:00:00Z'), change(2, 'in_progress', 'done', '2025-03-06T11:00:00Z')]],
    [3, [change(3, 'ready', 'in_progress', '2025-03-05T09:00:00Z')]],
  ]);

  it('counts what is not done at the end of each day, up to today', () => {
    const bd = computeBurndown(sprint, items, history, '2025-03-06');
    assert.equal(bd.total, 16);
    assert.deepEqual(bd.days.map((d) => d.date), ['2025-03-03', '2025-03-04', '2025-03-05', '2025-03-06', '2025-03-07']);
    assert.deepEqual(bd.days.map((d) => d.remaining), [16, 8, 8, 3, null]);
    assert.deepEqual(bd.days.map((d) => d.ideal), [16, 12, 8, 4, 0]);
    assert.deepEqual(JSON.parse(JSON.stringify(bd)).sprint_id, 1);
  });

  it('counts a change at midnight in the day it starts', () => {
    const h = new Map([[1, [change(1, 'in_progress', 'done', '2025-03-04T00:00:00Z')]]]);
    const bd = computeBurndown(sprint, items.slice(0, 1), h, '2025-03-04');
    assert.deepEqual(bd.days.slice(0, 2).map((d) => d.remaining), [8, 0]);
  });

  it('reads whether an item was done from its history', () => {
    const changes = [change(1, 'ready', 'in_progress', '2025-03-03T09:00:00Z'), change(1, 'in_progress', 'done', '2025-03-04T09:00:00Z')];
    assert.ok(!doneBy([], at('2025-03-05T00:00:00Z')));
    assert.ok(!doneBy(changes, at('2025-03-04T09:00:00Z')));
    assert.ok(doneBy(changes, at('2025-03-04T09:00:01Z')));
  });

  it('of a sprint of one day has an ideal of 0', () => {
    const one = new Sprint({ id: 1, start: '2025-03-03', end: '2025-03-03' });
    const bd = computeBurndown(one, items, history, '2025-03-03');
    assert.deepEqual(bd.days, [{ date: '2025-03-03', remaining: 16, ideal: 0 }]);
  });
});

describe('the velocity', () => {
  const sprints = [
    new Sprint({ id: 1, name: 'S1', end: '2025-03-14', state: 'closed' }),
    new Sprint({ id: 2, name: 'S2', end: '2025-03-28', state: 'closed' }),
    new Sprint({ id: 3, name: 'S3', end: '2025-04-11', state: 'closed' }),
    new Sprint({ id: 4, name: 'S4', end: '2025-04-25', state: 'closed' }),
  ];
  const items = [
    new Item({ id: 1, sprintId: 1, points: 13, status: 'done' }),
    new Item({ id: 2, sprintId: 2, points: 5, status: 'done' }),
    new Item({ id: 3, sprintId: 2, points: 3, status: 'ready' }),
    new Item({ id: 4, sprintId: 3, points: 8, status: 'done' }),
    new Item({ id: 5, sprintId: 4, points: 2, status: 'done' }),
  ];

  it('is the mean of the last closed sprints, the most recent first', () => {
    const v = computeVelocity(sprints, items, 3);
    assert.deepEqual(v.sprints.map((s) => s.name), ['S4', 'S3', 'S2']);
    assert.equal(v.mean, 5);
    assert.equal(computeVelocity(sprints, items, 4).mean, 7);
    assert.equal(computeVelocity(sprints, items).window, 3);
    assert.deepEqual(JSON.parse(JSON.stringify(computeVelocity(sprints, items, 1))), {
      window: 1,
      sprints: [{ sprint_id: 4, name: 'S4', end: '2025-04-25', points: 2 }],
      velocity: 2,
    });
  });

  it('orders sprints by their end, not their ID', () => {
    const shuffled = [sprints[2], sprints[0], sprints[3], sprints[1]];
    assert.deepEqual(computeVelocity(shuffled, items, 2).sprints.map((s) => s.sprintId), [4, 3]);
  });
});

describe('the summary', () => {
  it('sums up a sprint and its tasks', () => {
    const sprint = new Sprint({ id: 1, name: 'S1', goal: 'Pay', start: '2025-03-03', end: '2025-03-14', state: 'active', capacity: 20 });
    const items = [
      new Item({ id: 1, sprintId: 1, rank: 2, title: 'B', points: 5, status: 'done' }),
      new Item({ id: 2, sprintId: 1, rank: 1, title: 'A', points: 8, status: 'in_progress' }),
      new Item({ id: 3, sprintId: 0, rank: 3, title: 'C', points: 3, status: 'ready' }),
    ];
    const tasks = new Map([
      [2, [new Task({ remaining: 4 }), new Task({ remaining: 3 }), new Task({ done: true })]],
    ]);
    const s = summarize(sprint, items, tasks);
    assert.equal(s.committed, 13);
    assert.equal(s.completed, 5);
    assert.equal(s.itemsTotal, 2);
    assert.equal(s.itemsDone, 1);
    assert.equal(s.hoursLeft, 7);
    assert.equal(s.percent, 38);
    assert.deepEqual(s.items.map((si) => [si.title, si.tasksOpen, si.hoursLeft]), [['A', 2, 7], ['B', 0, 0]]);
    const json = JSON.parse(JSON.stringify(s));
    assert.equal(json.items_total, 2);
    assert.equal(json.items[0].tasks_open, 2);
  });

  it('of an empty sprint is all zero', () => {
    const s = summarize(new Sprint({ id: 1 }), [], new Map());
    assert.equal(s.percent, 0);
    assert.deepEqual(s.items, []);
  });
});
