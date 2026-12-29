import { invalid } from './errors.js';
import { validRole } from './role.js';
import { limitText, requireText, MAX_NAME_LEN } from './text.js';
import { formatTime, parseTime } from './time.js';

/** Returns an address trimmed and in lower case, the form it is stored in. */
export function normalizeEmail(email) {
  return String(email ?? '').trim().toLowerCase();
}

/** A member of the team, or a reader. */
export class User {
  constructor({ id = 0, name = '', email = '', role = '', createdAt = new Date(0) } = {}) {
    this.id = id;
    this.name = name;
    this.email = email;
    this.role = role;
    this.createdAt = createdAt;
  }

  /** Checks the user's fields. */
  validate() {
    requireText('name', this.name, MAX_NAME_LEN);
    validateEmail(this.email);
    if (!validRole(this.role)) {
      throw invalid('role', 'must be one of product_owner, scrum_master, developer, viewer');
    }
  }

  clone() {
    return new User(this);
  }

  toJSON() {
    return {
      id: this.id,
      name: this.name,
      email: this.email,
      role: this.role,
      created_at: formatTime(this.createdAt),
    };
  }

  static fromJSON(o) {
    return new User({ id: o.id, name: o.name, email: o.email, role: o.role, createdAt: parseTime(o.created_at) });
  }
}

/**
 * The small check worth doing on an address: one @, with text on each side and a dot in the
 * domain, and no spaces.
 */
function validateEmail(email) {
  if (email === '') {
    throw invalid('email', 'is required');
  }
  limitText('email', email, 254);
  const at = email.indexOf('@');
  const local = email.slice(0, at);
  const domain = email.slice(at + 1);
  if (at < 0 || local === '' || domain === '' || domain.includes('@') || !domain.includes('.') || /\s/.test(email)) {
    throw invalid('email', `"${email}" is not an email address`);
  }
}
