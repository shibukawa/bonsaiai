# Show what a sprint carried over

At the retrospective we look at the summary of the sprint that just closed. The items we did
not finish are no longer in it: when a sprint closes they go back to the backlog. I want the
summary to tell us **which items were carried over**, so we can talk about them.

## What it should do

The sprint summary, **`GET /api/sprints/{id}/summary`**, gets a field `"carried_over"`: the ids
of the items that went back to the backlog when the sprint was closed, in the order they had
then (the order in which they now head the backlog), for example `"carried_over": [12, 7]`.

- A closed sprint whose items were all done has `"carried_over": []`.
- A sprint that is not closed (planned or active) has `"carried_over": []` too.
- It is what happened at the close: it does not change when those items are moved, changed,
  planned into another sprint or done later.
- The rest of the summary is as it is now.
