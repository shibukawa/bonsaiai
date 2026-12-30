import { Action } from '../auth/roles.js';
import { Product } from '../model/product.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';

/**
 * @typedef {object} ProductInput what a new product is made of
 * @property {string} name
 * @property {string} [description]
 * @property {number} [wipLimit] the most items in progress at once, 0 for no limit
 */

export class Products extends Part {
  /** Returns every product. */
  list(actor) {
    allow(actor, Action.READ);
    return this.store.listProducts();
  }

  /** Returns the product with the ID. */
  get(actor, id) {
    allow(actor, Action.READ);
    return this.store.getProduct(id);
  }

  /**
   * Adds a product.
   * @param {ProductInput} input
   */
  create(actor, { name, description = '', wipLimit = 0 }) {
    allow(actor, Action.MANAGE_PRODUCT);
    const p = new Product({ name: String(name ?? '').trim(), description, wipLimit, createdAt: this.now() });
    p.validate();
    return this.store.createProduct(p);
  }

  /**
   * Changes a product's name or description: the fields of patch that are not undefined.
   * @param {Partial<ProductInput>} patch
   */
  update(actor, id, patch) {
    allow(actor, Action.MANAGE_PRODUCT);
    const p = this.store.getProduct(id);
    if (patch.name !== undefined) {
      p.name = patch.name.trim();
    }
    if (patch.description !== undefined) {
      p.description = patch.description;
    }
    if (patch.wipLimit !== undefined) {
      p.wipLimit = patch.wipLimit;
    }
    p.validate();
    this.store.updateProduct(p);
    return p;
  }

  /**
   * Deletes a product with its backlog and sprints. A product whose sprint is active cannot be
   * deleted.
   */
  delete(actor, id) {
    allow(actor, Action.MANAGE_PRODUCT);
    this.store.getProduct(id);
    const active = this.svc.sprints.active(id);
    if (active) {
      throw conflict(`product ${id} has an active sprint, "${active.name}": close it first`);
    }
    this.store.deleteProduct(id);
  }
}
