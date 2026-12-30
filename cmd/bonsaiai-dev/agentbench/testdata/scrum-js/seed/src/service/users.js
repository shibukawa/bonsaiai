import { Action } from '../auth/roles.js';
import { Role } from '../model/role.js';
import { normalizeEmail, User } from '../model/user.js';
import { NotFoundError } from '../store/errors.js';
import { UnknownUserError } from './errors.js';
import { allow, Part } from './part.js';

/**
 * @typedef {object} UserInput what a new user is made of
 * @property {string} name
 * @property {string} email
 * @property {string} role
 */

export class Users extends Part {
  /**
   * Returns the user with the email address.
   * @throws {UnknownUserError}
   */
  login(email) {
    try {
      return this.store.userByEmail(email);
    } catch (err) {
      if (err instanceof NotFoundError) {
        throw new UnknownUserError();
      }
      throw err;
    }
  }

  /** Returns the user with the ID. It is what the API uses to find who a session is of. */
  byId(id) {
    return this.store.getUser(id);
  }

  /** Returns every user. */
  list(actor) {
    allow(actor, Action.READ);
    return this.store.listUsers();
  }

  /**
   * Adds a user. Two users may not share an email address.
   * @param {UserInput} input
   */
  create(actor, input) {
    allow(actor, Action.MANAGE_USERS);
    return this.#create(input);
  }

  /**
   * Makes sure the service has a user to start with: if it has none, it adds a product owner
   * with the name and address given.
   * @returns {{user: User, added: boolean}}
   */
  ensureOwner(name, email) {
    const [first] = this.store.listUsers();
    if (first) {
      return { user: first, added: false };
    }
    return { user: this.#create({ name, email, role: Role.PRODUCT_OWNER }), added: true };
  }

  #create({ name, email, role }) {
    const u = new User({
      name: String(name ?? '').trim(),
      email: normalizeEmail(email),
      role,
      createdAt: this.now(),
    });
    u.validate();
    return this.store.createUser(u);
  }
}
