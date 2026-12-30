# Export the backlog as CSV

As a product owner I want to download a product's backlog as a CSV file, to open it in a
spreadsheet for the planning meeting with the stakeholders.

## The export

**`GET /api/products/{id}/items.csv`**: **200**, `Content-Type: text/csv` (a `; charset=utf-8`
after it is fine), and a body in CSV (RFC 4180: comma-separated, a field with a comma, a quote or
a line break is quoted, a quote inside doubled — as Python's `csv` module writes it):

- a header line, exactly: `id,rank,title,kind,status,points,sprint_id`
- then one line per item, in rank order (the top of the backlog first): its id, rank, title,
  kind, status, points and sprint id (`0` for none), numbers in decimal.

Example:

    id,rank,title,kind,status,points,sprint_id
    4,1,Checkout,story,ready,5,2
    1,2,"Crash on save, sometimes",bug,new,0,0

It lists exactly the items `GET /api/products/{id}/items` lists for the same query: it takes the
same parameters (`status`, `label`, `q`, `limit`, `offset`) with the same meaning and the same
defaults. A product with no item (or nothing that matches) gives the header line alone.

## Errors and access

The same as the JSON list, with the usual JSON error body: anyone logged in may export; without
a token **401**; no such product **404**; a bad parameter (an unknown status, a limit that is not
a number, ...) **422**.
