# Unfinished items come back from a closed sprint in the wrong order

At the end of a sprint, the items we did not finish go back to the top of the backlog. That
part works, but they come back **upside down**.

What I did: our backlog was A, B, C, D (all estimated and ready). I planned B, C and D into a
sprint, started it, finished D, and closed the sprint (`POST /api/sprints/{id}/close`) with B and
C still not done.

What I saw: the backlog (`GET /api/products/{id}/items`) read C, B, A, D. With three or more
unfinished items it is the same: they all come back, but last first.

What I expected: B, C, A, D: the unfinished items at the top in the order they had before (B
was above C), then the rest as it was. When only one item is left over it looks right, which is
why we did not notice at first.
