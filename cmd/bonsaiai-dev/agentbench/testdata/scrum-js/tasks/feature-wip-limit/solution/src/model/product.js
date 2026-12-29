import { invalid } from './errors.js';
import { limitText, requireText, MAX_DESCRIPTION_LEN, MAX_NAME_LEN } from './text.js';
import { formatTime, parseTime } from './time.js';

/** What a backlog is kept for. */
export class Product {
  constructor({ id = 0, name = '', description = '', wipLimit = 0, createdAt = new Date(0) } = {}) {
    this.id = id;
    this.name = name;
    this.description = description;
    /** The most of its items that may be in progress at once; 0 for no limit. */
    this.wipLimit = wipLimit;
    this.createdAt = createdAt;
  }

  /** Checks the product's fields. */
  validate() {
    requireText('name', this.name, MAX_NAME_LEN);
    limitText('description', this.description, MAX_DESCRIPTION_LEN);
    if (!Number.isInteger(this.wipLimit) || this.wipLimit < 0) {
      throw invalid('wip_limit', 'must be 0 (no limit) or a positive number of items');
    }
  }

  clone() {
    return new Product(this);
  }

  toJSON() {
    return {
      id: this.id,
      name: this.name,
      description: this.description,
      wip_limit: this.wipLimit,
      created_at: formatTime(this.createdAt),
    };
  }

  static fromJSON(o) {
    return new Product({
      id: o.id,
      name: o.name,
      description: o.description,
      wipLimit: o.wip_limit ?? 0,
      createdAt: parseTime(o.created_at),
    });
  }
}
