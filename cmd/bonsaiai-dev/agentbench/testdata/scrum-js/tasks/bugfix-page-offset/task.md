# Paging past the end of the backlog shows the last item again

The backlog list pages with `limit` and `offset`. When I ask for a page that starts past the end
of the list, I do not get an empty page: I get the last item of the backlog again.

What I did: a product with 3 items, A, B and C; `GET /api/products/{id}/items?limit=2&offset=4`
(the page does this when I click "next" on the last page after an item was removed).

What I saw: 200 with `"items"` holding C, the last item, as if the page started at it. The same
with `?offset=3` and `?offset=10`, so clicking "next" never ends. `?offset=2` works and gives C,
as it should.

What I expected: 200 with an empty page: `"items": []`, and `total`, `limit` and `offset` as for
any other page (total 3, offset 4). An empty backlog with any offset gives an empty page too,
as it does now.
