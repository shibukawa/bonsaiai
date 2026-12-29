import { ForbiddenError } from '../auth/roles.js';
import { ValidationError } from '../model/errors.js';
import { ConflictError, UnknownUserError } from '../service/errors.js';
import { DuplicateError, NotFoundError } from '../store/errors.js';

/** Error codes, the "code" of an error response. */
export const Code = Object.freeze({
  BAD_REQUEST: 'bad_request',
  UNAUTHORIZED: 'unauthorized',
  FORBIDDEN: 'forbidden',
  NOT_FOUND: 'not_found',
  CONFLICT: 'conflict',
  INVALID: 'invalid',
  INTERNAL: 'internal',
});

/** An error with the response it gives. */
export class HttpError extends Error {
  constructor(status, code, message) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
    this.code = code;
  }
}

/** Returns a 400 error: a body that is not the JSON expected. */
export function badRequest(message) {
  return new HttpError(400, Code.BAD_REQUEST, message);
}

/** Returns a 401 error: a request without a valid session. */
export function unauthorized() {
  return new HttpError(401, Code.UNAUTHORIZED, 'log in first: send Authorization: Bearer TOKEN');
}

/** Returns a 404 error for a path no route has, or an ID that names no record. */
export function notFound(message = 'no such API route') {
  return new HttpError(404, Code.NOT_FOUND, message);
}

/**
 * The body of an error response.
 * @typedef {{error: {code: string, message: string, field?: string}}} ErrorBody
 */

/**
 * Returns the status and body of the response to an error. An error the client did not cause
 * is a 500 whose message tells nothing of it.
 * @param {unknown} err
 * @returns {[number, ErrorBody]}
 */
export function describe(err) {
  const body = (code, message, field) => ({ error: field ? { code, message, field } : { code, message } });
  if (err instanceof HttpError) {
    return [err.status, body(err.code, err.message)];
  }
  if (err instanceof ValidationError) {
    return [422, body(Code.INVALID, err.message, err.field)];
  }
  if (err instanceof ForbiddenError) {
    return [403, body(Code.FORBIDDEN, err.message)];
  }
  if (err instanceof UnknownUserError) {
    return [401, body(Code.UNAUTHORIZED, err.message)];
  }
  if (err instanceof NotFoundError) {
    return [404, body(Code.NOT_FOUND, err.message)];
  }
  if (err instanceof DuplicateError || err instanceof ConflictError) {
    return [409, body(Code.CONFLICT, err.message)];
  }
  return [500, body(Code.INTERNAL, 'internal error')];
}
