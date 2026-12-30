import { requireText, MAX_COMMENT_LEN } from './text.js';
import { formatTime, parseTime } from './time.js';

/** A note a user left on an item. */
export class Comment {
  constructor({ id = 0, itemId = 0, authorId = 0, body = '', createdAt = new Date(0) } = {}) {
    this.id = id;
    this.itemId = itemId;
    this.authorId = authorId;
    this.body = body;
    this.createdAt = createdAt;
  }

  /** Checks the comment's fields. */
  validate() {
    requireText('body', this.body, MAX_COMMENT_LEN);
  }

  clone() {
    return new Comment(this);
  }

  toJSON() {
    return {
      id: this.id,
      item_id: this.itemId,
      author_id: this.authorId,
      body: this.body,
      created_at: formatTime(this.createdAt),
    };
  }

  static fromJSON(o) {
    return new Comment({ id: o.id, itemId: o.item_id, authorId: o.author_id, body: o.body, createdAt: parseTime(o.created_at) });
  }
}
