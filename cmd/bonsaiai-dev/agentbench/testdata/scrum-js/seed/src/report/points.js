// What the team looks at to plan and to follow a sprint (velocity, burndown and a sprint's
// summary) is computed from the records it is given; none of them is changed.

import { Status } from '../model/workflow.js';

/** How many closed sprints the velocity is the mean of, unless asked otherwise. */
export const DEFAULT_VELOCITY_WINDOW = 3;

/** Returns the items planned into a sprint, leaving out those removed. */
export function inSprint(items, sprintId) {
  return items.filter((it) => it.sprintId === sprintId && it.status !== Status.REMOVED);
}

/** Returns the points of a sprint's items that are done. */
export function donePoints(items, sprintId) {
  return sum(inSprint(items, sprintId).filter((it) => it.status === Status.DONE));
}

/** Returns the points of every item planned into a sprint. */
export function committedPoints(items, sprintId) {
  return sum(inSprint(items, sprintId));
}

function sum(items) {
  return items.reduce((total, it) => total + it.points, 0);
}

/** Rounds x to two decimals. */
export function round2(x) {
  return Math.round(x * 100) / 100;
}
