// The rules of the backlog: who may do what, how items are ranked, estimated and planned, and
// how sprints start and close. The API calls it with the user a request comes from (the
// actor); it keeps its records in a store.

import { SystemClock } from '../clock.js';
import { dateOf } from '../model/date.js';
import { Comments } from './comments.js';
import { Items } from './items.js';
import { Planning } from './planning.js';
import { Products } from './products.js';
import { Backlog } from './query.js';
import { Ranking } from './ranking.js';
import { Reports } from './reports.js';
import { Sprints } from './sprints.js';
import { Workflow } from './status.js';
import { Tasks } from './tasks.js';
import { Users } from './users.js';

export class Service {
  /**
   * @param {import('../store/memory.js').MemoryStore} store where the records are kept
   * @param {import('../clock.js').Clock} [clock] the time (the system's clock by default)
   */
  constructor(store, clock = new SystemClock()) {
    this.store = store;
    this.clock = clock;
    this.users = new Users(this);
    this.products = new Products(this);
    this.items = new Items(this);
    this.backlog = new Backlog(this);
    this.ranking = new Ranking(this);
    this.workflow = new Workflow(this);
    this.planning = new Planning(this);
    this.sprints = new Sprints(this);
    this.tasks = new Tasks(this);
    this.comments = new Comments(this);
    this.reports = new Reports(this);
  }

  /** Returns the service's time. */
  now() {
    return this.clock.now();
  }

  /** Returns the day it is (in UTC), by the service's clock. */
  today() {
    return dateOf(this.now());
  }
}
