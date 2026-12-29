import { Action } from '../auth/roles.js';
import { Comment } from '../model/comment.js';
import { Status } from '../model/workflow.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';

export class Comments extends Part {
  /** Returns the comments on an item, oldest first. */
  list(actor, itemId) {
    allow(actor, Action.READ);
    this.store.getItem(itemId);
    return this.store.listComments(itemId);
  }

  /** Adds a comment by actor to an item that is not removed. */
  add(actor, itemId, body) {
    allow(actor, Action.COMMENT);
    const it = this.store.getItem(itemId);
    if (it.status === Status.REMOVED) {
      throw conflict(`item ${itemId} is removed`);
    }
    const c = new Comment({ itemId, authorId: actor.id, body: String(body ?? '').trim(), createdAt: this.now() });
    c.validate();
    return this.store.createComment(c);
  }
}
