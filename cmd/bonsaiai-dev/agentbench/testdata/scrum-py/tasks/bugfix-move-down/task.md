# Moving an item down the backlog mixes up the order

When I drag an item **down** the backlog, the order goes wrong. Moving items up works fine.

What I did, in a product whose backlog was A, B, C, D, E (ranks 1 to 5): I moved A to rank 3
(`POST /api/items/{id}/move` with `{"rank": 3}`, which the page sends when I drop it).

What I saw: the answer said A has rank 3, but the backlog (`GET /api/products/{id}/items`) then
read B, A, C, D, E with the ranks 1, 3, 3, 4, 5: two items at rank 3 and nobody at rank 2.
Moving more items down after that makes it worse.

What I expected: B, C, A, D, E with the ranks 1, 2, 3, 4, 5. The items between the old place
and the new one should each move up one place, as they move down one place when I move an
item up.
