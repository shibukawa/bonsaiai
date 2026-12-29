# A WIP limit per product

As a scrum master I want to cap how many items of a product can be **in progress** at the same
time (a WIP limit), so that the team finishes work before it starts more.

## The product

A product gets a field `"wip_limit"`: a whole number, `0` meaning no limit (the default, and
what every existing product has). It is in the product's JSON wherever a product is returned,
and it can be given when the product is created and changed later, like its name:

    POST /api/products {"name": "Shop", "wip_limit": 2}
      201 {"id": 1, "name": "Shop", "description": "", "wip_limit": 2, ...}
    PATCH /api/products/1 {"wip_limit": 3}
      200 {"id": 1, ..., "wip_limit": 3, ...}
    POST /api/products {"name": "Blog"}
      201 {"id": 2, ..., "wip_limit": 0, ...}

A negative `wip_limit` is **422** (code `invalid`), on create and on change.

## The rule

When a product's `wip_limit` is N > 0 and N of its items are already `in_progress`, moving one
more of its items to `in_progress` (`POST /api/items/{id}/status {"status": "in_progress"}`,
from `ready` or a reopened `done`) is **409** (code `conflict`), and the item keeps its status.
Once one of them is done (or leaves `in_progress` otherwise), the next one may start. Other
products' items do not count. With `wip_limit` 0 nothing changes.
