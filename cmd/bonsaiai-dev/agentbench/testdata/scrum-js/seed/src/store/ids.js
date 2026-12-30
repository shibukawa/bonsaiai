/** Hands out increasing IDs, one counter per kind of record, starting from 1. */
export class Sequence {
  constructor() {
    /** @type {Map<string, number>} */
    this.last = new Map();
  }

  /** Returns the next ID of kind. */
  next(kind) {
    const id = (this.last.get(kind) ?? 0) + 1;
    this.last.set(kind, id);
    return id;
  }

  /** Makes sure the IDs of kind handed out from now on are above id. */
  atLeast(kind, id) {
    if ((this.last.get(kind) ?? 0) < id) {
      this.last.set(kind, id);
    }
  }

  /** Returns the last ID of each kind, as the file keeps them. */
  toJSON() {
    return Object.fromEntries([...this.last].sort(([a], [b]) => a.localeCompare(b)));
  }
}
