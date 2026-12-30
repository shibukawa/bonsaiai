/** No record has the ID (or key) asked for. The API answers it with 404. */
export class NotFoundError extends Error {
  /**
   * @param {string} kind the kind of record, "item"
   * @param {number|string} key its ID, or what it was looked up by
   */
  constructor(kind, key) {
    super(`${kind} ${key}: not found`);
    this.name = 'NotFoundError';
    this.kind = kind;
  }
}

/** A record would take a key another one has. The API answers it with 409. */
export class DuplicateError extends Error {
  constructor(message) {
    super(`${message}: already exists`);
    this.name = 'DuplicateError';
  }
}
