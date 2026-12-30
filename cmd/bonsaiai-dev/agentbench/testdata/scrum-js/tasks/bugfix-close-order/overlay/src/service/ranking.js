// The ranking of a product's backlog: every item but those removed has a rank, from 1 at the
// top to n at the bottom, without gaps.

import { Action } from '../auth/roles.js';
import { invalid } from '../model/errors.js';
import { conflict } from './errors.js';
import { allow, Part } from './part.js';

/** Orders items by rank, then by ID. */
export function byRank(a, b) {
  return a.rank - b.rank || a.id - b.id;
}

/**
 * Moves the item at rank from to rank to, in items ranked 1..n, and moves those between by one
 * place toward the place it left. It changes items in place and returns those whose rank
 * changed.
 * @param {import('../model/item.js').Item[]} items
 * @param {number} from
 * @param {number} to
 */
export function shift(items, from, to) {
  const changed = [];
  for (const it of items) {
    if (it.rank === from) {
      it.rank = to;
    } else if (to < from && it.rank >= to && it.rank < from) {
      it.rank++; // moving up: those passed go down
    } else if (to > from && it.rank > from && it.rank <= to) {
      it.rank--; // moving down: those passed go up
    } else {
      continue;
    }
    changed.push(it);
  }
  return changed;
}

/**
 * Moves up by one place the items ranked below rank, the place of an item that leaves the
 * ranking. It changes items in place and returns those it moved.
 */
export function closeGap(items, rank) {
  const changed = [];
  for (const it of items) {
    if (it.rank > rank) {
      it.rank--;
      changed.push(it);
    }
  }
  return changed;
}

/**
 * Returns items, which are in rank order, with those that lift picks first (in the order they
 * were) and the others after them, ranked again from 1.
 * @param {import('../model/item.js').Item[]} items
 * @param {(it: import('../model/item.js').Item) => boolean} lift
 */
export function liftToTop(items, lift) {
  const order = [];
  for (const it of items) {
    if (lift(it)) {
      order.unshift(it);
    }
  }
  for (const it of items) {
    if (!lift(it)) {
      order.push(it);
    }
  }
  order.forEach((it, i) => {
    it.rank = i + 1;
  });
  return order;
}

export class Ranking extends Part {
  /** Returns a product's ranked items, the top first. */
  ranked(productId) {
    return this.store.listItems(productId).filter((it) => it.ranked).sort(byRank);
  }

  /**
   * Puts an item at a rank of its backlog. The items between its old place and the new one
   * move by one place to make room.
   */
  move(actor, id, rank) {
    allow(actor, Action.RANK_ITEMS);
    let it = this.store.getItem(id);
    if (!it.ranked) {
      throw conflict(`item ${id} is removed and has no rank`);
    }
    const items = this.ranked(it.productId);
    if (!Number.isInteger(rank) || rank < 1 || rank > items.length) {
      throw invalid('rank', `must be between 1 and ${items.length}`);
    }
    if (rank === it.rank) {
      return it;
    }
    const changed = shift(items, it.rank, rank);
    const now = this.now();
    for (const c of changed) {
      if (c.id === id) {
        c.updatedAt = now;
        it = c;
      }
    }
    this.store.updateItems(changed);
    return it;
  }
}
