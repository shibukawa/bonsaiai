import { Status } from '../model/workflow.js';
import { committedPoints, donePoints, inSprint } from './points.js';

/** Where a sprint stands, or how it ended. */
export class Summary {
  constructor(fields) {
    Object.assign(this, fields);
  }

  toJSON() {
    return {
      sprint_id: this.sprintId,
      name: this.name,
      goal: this.goal,
      state: this.state,
      start: this.start,
      end: this.end,
      capacity: this.capacity,
      committed: this.committed,
      completed: this.completed,
      items_total: this.itemsTotal,
      items_done: this.itemsDone,
      hours_left: this.hoursLeft,
      percent: this.percent,
      items: this.items.map((si) => ({
        id: si.id,
        title: si.title,
        kind: si.kind,
        status: si.status,
        points: si.points,
        tasks_open: si.tasksOpen,
        hours_left: si.hoursLeft,
      })),
      carried_over: this.carriedOver,
    };
  }
}

/**
 * Returns the summary of a sprint, given the items of its product and the tasks of those
 * items (a Map by item ID). Its items are in backlog order; its percent is the share of the
 * committed points that is done, 0 to 100.
 * @param {import('../model/sprint.js').Sprint} sprint
 * @param {import('../model/item.js').Item[]} items
 * @param {Map<number, import('../model/task.js').Task[]>} tasks
 */
export function summarize(sprint, items, tasks) {
  const planned = inSprint(items, sprint.id).sort((a, b) => a.rank - b.rank || a.id - b.id);
  const committed = committedPoints(items, sprint.id);
  const completed = donePoints(items, sprint.id);
  let itemsDone = 0;
  let hoursLeft = 0;
  const summaryItems = planned.map((it) => {
    const open = (tasks.get(it.id) ?? []).filter((t) => !t.done);
    const si = {
      id: it.id,
      title: it.title,
      kind: it.kind,
      status: it.status,
      points: it.points,
      tasksOpen: open.length,
      hoursLeft: open.reduce((h, t) => h + t.remaining, 0),
    };
    if (it.status === Status.DONE) {
      itemsDone++;
    }
    hoursLeft += si.hoursLeft;
    return si;
  });
  return new Summary({
    sprintId: sprint.id,
    name: sprint.name,
    goal: sprint.goal,
    state: sprint.state,
    start: sprint.start,
    end: sprint.end,
    capacity: sprint.capacity,
    committed,
    completed,
    itemsTotal: planned.length,
    itemsDone,
    hoursLeft,
    percent: committed > 0 ? Math.floor((completed * 100) / committed) : 0,
    items: summaryItems,
    carriedOver: [...(sprint.carriedOver ?? [])],
  });
}
