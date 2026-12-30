/**
 * A field whose value is not acceptable. The API answers it with 422 and the field's name.
 */
export class ValidationError extends Error {
  /**
   * @param {string} field the field, as it is named in the JSON
   * @param {string} message what is wrong with its value
   */
  constructor(field, message) {
    super(`${field}: ${message}`);
    this.name = 'ValidationError';
    this.field = field;
  }
}

/**
 * Returns a ValidationError for a field, for the caller to throw.
 * @param {string} field
 * @param {string} message
 */
export function invalid(field, message) {
  return new ValidationError(field, message);
}
