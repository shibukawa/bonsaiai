# Paging past the end of the backlog gives an internal error

The backlog list pages with `limit` and `offset`. When I ask for a page that starts past the end
of the list, the server fails.

What I did: a product with 3 items; `GET /api/products/{id}/items?limit=2&offset=4` (the page
does this when I click "next" on the last page after an item was removed).

What I saw: 500, `{"error": {"code": "internal", "message": "internal error"}}`. The same with
`?offset=10`. `?offset=2` works and gives the last item.

What I expected: 200 with an empty page: `"items": []`, and `total`, `limit` and `offset` as for
any other page (total 3, offset 4). An empty backlog with any offset gives an empty page too,
as it does now.
