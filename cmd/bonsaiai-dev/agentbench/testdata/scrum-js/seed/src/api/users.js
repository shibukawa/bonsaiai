import { invalid } from '../model/errors.js';
import { decode, writeJSON } from './json.js';

/** POST /api/login {"email": ...}: starts a session for the user with the address. */
export function login({ svc, sessions }) {
  return async ({ req, res }) => {
    const body = await decode(req, { email: 'string' });
    if (!body.email) {
      throw invalid('email', 'is required');
    }
    const user = svc.users.login(body.email);
    writeJSON(res, 200, { token: sessions.create(user.id), user });
  };
}

/** GET /api/me: the user logged in. */
export function me() {
  return ({ res, actor }) => writeJSON(res, 200, actor);
}

/** GET /api/users. */
export function list({ svc }) {
  return ({ res, actor }) => writeJSON(res, 200, { users: svc.users.list(actor) });
}

/** POST /api/users {"name", "email", "role"}. */
export function create({ svc }) {
  return async ({ req, res, actor }) => {
    const body = await decode(req, { name: 'string', email: 'string', role: 'string' });
    const user = svc.users.create(actor, { name: body.name ?? '', email: body.email ?? '', role: body.role ?? '' });
    writeJSON(res, 201, user);
  };
}
