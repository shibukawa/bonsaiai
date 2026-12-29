/**
 * Returns the token of an Authorization header "Bearer TOKEN", or "".
 * @param {string | undefined} header
 */
export function bearerToken(header) {
  const h = String(header ?? '').trim();
  const space = h.indexOf(' ');
  if (space < 0 || h.slice(0, space).toLowerCase() !== 'bearer') {
    return '';
  }
  return h.slice(space + 1).trim();
}
