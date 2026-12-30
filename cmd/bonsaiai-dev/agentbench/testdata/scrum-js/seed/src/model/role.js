/**
 * What a user does in the team, which decides what they may change.
 * @enum {string}
 */
export const Role = Object.freeze({
  PRODUCT_OWNER: 'product_owner',
  SCRUM_MASTER: 'scrum_master',
  DEVELOPER: 'developer',
  VIEWER: 'viewer',
});

/** Every role, the most powerful first. */
export const ROLES = Object.freeze(Object.values(Role));

/** Reports whether r is one of ROLES. */
export function validRole(r) {
  return ROLES.includes(r);
}
