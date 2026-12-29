/**
 * A request the rules of the backlog do not allow in the present state of things: a move the
 * workflow forbids, a sprint over its capacity, a second active sprint. The API answers it with
 * 409.
 */
export class ConflictError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ConflictError';
  }
}

/** Returns a ConflictError, for the caller to throw. */
export function conflict(message) {
  return new ConflictError(message);
}

/** No user has the email address someone logs in with. The API answers it with 401. */
export class UnknownUserError extends Error {
  constructor() {
    super('no user has this email address');
    this.name = 'UnknownUserError';
  }
}
