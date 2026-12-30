// What each role may do.

import { Role } from '../model/role.js';

/**
 * Something a user may or may not be allowed to do.
 * @enum {string}
 */
export const Action = Object.freeze({
  READ: 'read', // see products, backlogs, sprints and reports
  CHANGE_STATUS: 'change_status', // move an item along the workflow
  MANAGE_TASKS: 'manage_tasks', // add, change and delete an item's tasks
  COMMENT: 'comment', // comment on an item
  MANAGE_SPRINTS: 'manage_sprints', // create, change, start and close sprints, plan them
  MANAGE_ITEMS: 'manage_items', // create and change items, estimate and assign them
  RANK_ITEMS: 'rank_items', // move an item in the backlog
  REMOVE_ITEMS: 'remove_items', // take an item out of the backlog
  MANAGE_PRODUCT: 'manage_product', // create, change and delete products
  MANAGE_USERS: 'manage_users', // add users
});

const team = [Action.READ, Action.CHANGE_STATUS, Action.MANAGE_TASKS, Action.COMMENT];

/** What each role may do. Each role may do what the one below it may. */
const grants = {
  [Role.VIEWER]: [Action.READ],
  [Role.DEVELOPER]: team,
  [Role.SCRUM_MASTER]: [...team, Action.MANAGE_SPRINTS],
  [Role.PRODUCT_OWNER]: Object.values(Action),
};

const roleNames = {
  [Role.PRODUCT_OWNER]: 'product owner',
  [Role.SCRUM_MASTER]: 'scrum master',
  [Role.DEVELOPER]: 'developer',
  [Role.VIEWER]: 'viewer',
};

const actionNames = {
  [Action.READ]: 'read the backlog',
  [Action.CHANGE_STATUS]: "change an item's status",
  [Action.MANAGE_TASKS]: 'change tasks',
  [Action.COMMENT]: 'comment',
  [Action.MANAGE_SPRINTS]: 'manage sprints',
  [Action.MANAGE_ITEMS]: 'change items',
  [Action.RANK_ITEMS]: 'rank items',
  [Action.REMOVE_ITEMS]: 'remove items',
  [Action.MANAGE_PRODUCT]: 'manage products',
  [Action.MANAGE_USERS]: 'add users',
};

/** A user may not do what they asked. The API answers it with 403. */
export class ForbiddenError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ForbiddenError';
  }
}

/** Reports whether a user with the role may do the action. */
export function can(role, action) {
  return (grants[role] ?? []).includes(action);
}

/**
 * Returns if the user may do the action.
 * @param {{role: string}} user
 * @param {string} action
 * @throws {ForbiddenError} if they may not
 */
export function requireAction(user, action) {
  if (!can(user.role, action)) {
    const who = roleNames[user.role] ?? 'user without a role';
    throw new ForbiddenError(`a ${who} may not ${actionNames[action] ?? action}`);
  }
}
