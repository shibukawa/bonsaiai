import { limitText, requireText, MAX_DESCRIPTION_LEN, MAX_NAME_LEN } from './text.js';
import { formatTime, parseTime } from './time.js';

/** What a backlog is kept for. */
export class Product {
  constructor({ id = 0, name = '', description = '', createdAt = new Date(0) } = {}) {
    this.id = id;
    this.name = name;
    this.description = description;
    this.createdAt = createdAt;
  }

  /** Checks the product's fields. */
  validate() {
    requireText('name', this.name, MAX_NAME_LEN);
    limitText('description', this.description, MAX_DESCRIPTION_LEN);
  }

  clone() {
    return new Product(this);
  }

  toJSON() {
    return {
      id: this.id,
      name: this.name,
      description: this.description,
      created_at: formatTime(this.createdAt),
    };
  }

  static fromJSON(o) {
    return new Product({ id: o.id, name: o.name, description: o.description, createdAt: parseTime(o.created_at) });
  }
}
