# The burndown still counts a reopened item as done

We finished a story on the first day of the sprint, and the burndown went down by its points.
On the second day the tester found a problem and we reopened it (moved it from done back to
in progress). The burndown (`GET /api/sprints/{id}/burndown`, the chart on the board) still
shows its points as burned on the second day and after, as if it were done.

What I did, in a sprint of two stories of 8 and 5 points:

1. day 1: the 8-point story went to in progress, then done;
2. day 2: it went from done back to in progress (reopened).

What I saw for the remaining points: day 1: 5, day 2: 5.

What I expected: day 1: 5, day 2: 13. An item counts as done on a day only if it is done at the
end of that day; once it is done again, it should burn down again.
