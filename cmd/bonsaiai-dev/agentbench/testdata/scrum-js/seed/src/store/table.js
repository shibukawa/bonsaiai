import { NotFoundError } from './errors.js';

/**
 * The records of one kind, by ID. A table hands out copies (each record has a clone method):
 * what a caller changes is stored only when it says so.
 * @template {{id: number, clone(): T}} T
 */
export class Table {
  /** @param {string} kind the kind of record, for errors */
  constructor(kind) {
    this.kind = kind;
    /** @type {Map<number, T>} */
    this.rows = new Map();
  }

  /** Stores a record that has its ID. */
  put(record) {
    this.rows.set(record.id, record.clone());
  }

  /** Reports whether a record has the ID. */
  has(id) {
    return this.rows.has(id);
  }

  /**
   * Returns the record with the ID.
   * @throws {NotFoundError}
   */
  get(id) {
    const r = this.rows.get(id);
    if (!r) {
      throw new NotFoundError(this.kind, id);
    }
    return r.clone();
  }

  /** Throws NotFoundError unless a record has the ID. */
  mustHave(id) {
    if (!this.rows.has(id)) {
      throw new NotFoundError(this.kind, id);
    }
  }

  /**
   * Returns the records that keep says to (all of them without it), in the order of their IDs.
   * @param {(r: T) => boolean} [keep]
   * @returns {T[]}
   */
  list(keep) {
    const out = [];
    for (const r of this.rows.values()) {
      if (!keep || keep(r)) {
        out.push(r.clone());
      }
    }
    return out.sort((a, b) => a.id - b.id);
  }

  /** Deletes the record with the ID, if there is one. */
  delete(id) {
    this.rows.delete(id);
  }

  /** Deletes the records that drop says to. */
  deleteWhere(drop) {
    for (const [id, r] of this.rows) {
      if (drop(r)) {
        this.rows.delete(id);
      }
    }
  }
}
