# agentbench: the scrum track

[日本語](agentbench-scrum.ja.md)

The Exercism problems of `bonsaiai-dev agentbench` are one file each: the agent never has to
find the code it works on. The scrum track measures what they cannot: work in a project too
large to read whole, where a model spends rounds and context finding its way (grep, read, the
tool explore of ai/codegraph). Its problems are ours, written for it, so no model has seen them.

The project is a web service that keeps a Scrum team's backlog: products, backlog items, sprints,
tasks, users. Go's standard library only; its data in memory and in a JSON file; a static HTML
and JavaScript page served by the same program.

## Three tiers

| tier | the agent starts from | the task reads like | scored by |
|---|---|---|---|
| `greenfield` | an empty module (go.mod, AGENTS.md) | a specification of a small service | hidden tests of its HTTP API, a share of them passing |
| `feature` | the seed project | a backlog item: what a user wants | hidden tests of the feature, and the seed's own tests still passing |
| `bugfix` | the seed project with a bug put in | a bug report: what a user saw, not where | hidden tests of the bug, and the seed's own tests still passing |

A `bugfix` problem's bug is one the seed's own tests do not catch: they pass on the buggy copy.
The report names a symptom (a number on a page, a status code), not a file or a function, so
that finding the place is part of the work.

## Where the files are

    cmd/bonsaiai-dev/agentbench/testdata/scrum/
      seed/                the seed project (its go.mod is go.mod.seed: see below)
      tasks/ID/
        task.md            the task as the agent gets it
        overlay/           files put over the seed (or into the empty module) before the agent
                           starts: a bugfix problem's buggy files
        tests/             hidden tests, put into the copy that is scored
        tests.count        the hidden tests and subtests (what go test -v passes on the solution)
        solution/          files put over the start to solve it (for verify alone)

The seed's go.mod is kept as `go.mod.seed` (and a greenfield problem's as
`overlay/go.mod.seed`), renamed when a copy is made: a directory with a go.mod is another module,
which go:embed does not take, and under testdata/ the repository's own go build ./... and go test
./... leave it alone.

## Scoring

The agent works in a copy: the seed and the overlay (bugfix, feature) or the overlay alone
(greenfield), with an AGENTS.md that names the test command, `go test ./...`. Scoring makes a
fresh copy of the agent's files, puts back every test file of the start (`*_test.go` as they
were; those the agent added are removed: a failing test of its own does not count against it,
a test it rewrote does not count for it), adds the hidden tests and runs `go test -v ./...`.

- `Passed`: every test passes.
- `TestsPassed` / `TestsTotal`: the hidden tests and subtests that passed (`--- PASS` lines of
  the hidden tests' names), of tests.count: a solution that does not compile passes none of them.
  A greenfield problem is rarely all or nothing.
- `TestsChanged`: the agent changed or removed a test file of the start.

`agentbench verify` checks each problem without a model: on the start the hidden tests fail and
(feature, bugfix) the seed's own tests pass; with the solution over the start, everything passes.

## The seed project

Module `example.com/scrum`, Go 1.24, no dependencies. 94 files of Go, 4,300 lines of code and
3,100 of tests, and 540 of HTML, CSS and JavaScript: far more than the 32K tokens of context the
agent keeps, so it cannot read all of it.

    cmd/scrumd/main.go         flags -addr, -data FILE (JSON); serves the API and the page
    internal/model/            the types, their validation, the status workflow
    internal/store/            Store (an interface), the memory store, the JSON file, IDs
    internal/auth/             users, roles, sessions (tokens), what each role may do
    internal/service/          the backlog's rules: ranking, estimating, planning, sprints
    internal/report/           velocity, burndown, a sprint's summary
    internal/api/              HTTP handlers (net/http patterns), JSON in and out, errors,
                               middleware (auth, logging, recovery)
    internal/clock/            the time, which tests set
    web/                       index.html, app.js, style.css (go:embed), the page
    *_test.go                  the seed's own tests, of every package

### The domain

- **User**: ID, Name, Email, Role: `product_owner`, `scrum_master`, `developer`, `viewer`.
- **Product**: ID, Name, Description, CreatedAt.
- **Item** (a product backlog item): ID, ProductID, Title, Description, Kind (`story`, `bug`,
  `chore`), Status (`new`, `ready`, `in_progress`, `done`, `removed`), Points (0: not estimated;
  else 1, 2, 3, 5, 8, 13, 21), Rank (its place in the product's backlog, 1 for the top), SprintID
  (0: none), AssigneeID (0: none), Labels, CreatedAt, UpdatedAt.
- **Sprint**: ID, ProductID, Name, Goal, Start and End (dates), State (`planned`, `active`,
  `closed`), Capacity (points).
- **Task**: ID, ItemID, Title, Done, Remaining (hours).
- **Comment**: ID, ItemID, AuthorID, Body, CreatedAt.
- **Change**: ItemID, From, To (statuses), At: the history of an item's status, which the
  burndown is drawn from.

### The rules

- Status: `new` → `ready` (a story must be estimated first) → `in_progress` (the item must be in
  the active sprint) → `done`; `done` → `in_progress` (reopened); any → `removed` (the product
  owner alone). Another change is 409.
- Ranks are 1..n in each product, without gaps; moving an item to a place shifts those between.
  A new item goes to the bottom; a removed one leaves the ranking.
- Planning: an item goes into a planned or active sprint of its product when it is `ready` (or
  `in_progress`) and the sprint's points stay within its capacity (409 past it).
- One active sprint per product. Starting a sprint makes it active; closing it makes it closed,
  and its items not done go back to the backlog (SprintID 0, status `ready`) at the top, in
  their order.
- Velocity: the mean of the points done in the last N closed sprints (N = 3 by default).
- Burndown: for each day of a sprint, the points of its items not yet done at the end of that day.
- Roles: a viewer reads; a developer also changes items' status, tasks and comments; a scrum
  master also manages sprints; the product owner everything (products, items, ranking, removal).

### The API

JSON in and out, under `/api`; a token from `POST /api/login {"email": ...}` in
`Authorization: Bearer TOKEN`. Errors are `{"error": {"code": "...", "message": "..."}}` with
400 (bad JSON), 401, 403, 404, 409 (a rule), 422 (a field's value).

    POST   /api/login
    GET    /api/me
    GET    /api/users                          POST /api/users
    GET    /api/products                       POST /api/products
    GET    /api/products/{id}                  PATCH, DELETE
    GET    /api/products/{id}/items            ?status= &label= &q= &limit= &offset=
    POST   /api/products/{id}/items
    GET    /api/items/{id}                     PATCH, DELETE
    POST   /api/items/{id}/move                {"rank": N}
    POST   /api/items/{id}/status              {"status": "..."}
    GET    /api/items/{id}/tasks               POST
    PATCH  /api/tasks/{id}                     DELETE
    GET    /api/items/{id}/comments            POST
    GET    /api/products/{id}/sprints          POST
    GET    /api/sprints/{id}                   PATCH
    POST   /api/sprints/{id}/items             {"item_id": N}
    DELETE /api/sprints/{id}/items/{item}
    POST   /api/sprints/{id}/start             POST /api/sprints/{id}/close
    GET    /api/sprints/{id}/burndown          GET /api/sprints/{id}/summary
    GET    /api/products/{id}/velocity         ?sprints=N

The page (`/`) logs in, shows a product's backlog in rank order with drag to rank, the active
sprint's board (columns by status) and its burndown as a plain SVG.

## Greenfield problems

The same domain, smaller: each specification names what the hidden tests use, so that a solution
of any shape can be tested:

- the module is `example.com/scrum`, and its root package `scrum` has
  `func NewHandler() http.Handler`, a new service with no data, which the tests drive with
  `net/http/httptest`;
- the routes, the JSON fields and the status codes of the specification.

From the smallest: items alone (create, list in rank order, change, move, delete, validation);
then sprints with capacity and velocity; then the page served beside the API.

## Problems

problems.txt names them as `scrum/ID TIER DIFFICULTY`, with the Exercism ones. The difficulty is
how far the work reaches: 1 is one function the task names, 3 a place the agent has to find,
5 a change across the packages (model, store, service, API, page), 7 one that many places
depend on.

## Running

    bonsaiai-dev agentbench verify --only scrum
    bonsaiai-dev agentbench run -m MODEL --only scrum --config check
    bonsaiai-dev agentbench run -m MODEL --only scrum --config explore
    bonsaiai-dev agentbench report

The track needs no fetch: its files are in agentbench (go:embed). Besides check, two configs are
for it: `explore` (check, and the tool explore of ai/codegraph among the tools) and `map`
(explore, and a map of the code of 2,000 characters in the system prompt, `--code-map`). The
report's table "Finding the way" holds what tells them apart: the hidden tests passed, the
tokens of all the prompts of a run (each round reads the conversation again), and the calls of
each tool.

## Ports: scrum-js, scrum-py

The seed and its feature and bugfix problems ported to JavaScript (`testdata/scrum-js`: Node's
built-in modules, `node --test`, about 5,600 lines) and Python (`testdata/scrum-py`: its
standard library, unittest, about 6,000 lines), with the same HTTP API and the same task.md
(bugfix-page-offset's symptom is the last item shown again: neither language's slicing fails
past the end). Their test files are those under test/ and tests/; the hidden tests that pass are
counted from node's "# pass N" and unittest's "Ran N tests" less its failures and errors.

## What it has shown (AMD, 2026-12)

- gpt-oss-20b with explore: 15–30 % fewer tokens of prompt for the same bugs solved, in all
  three languages; its one miss was an edit whose `old` occurred twice in the file (explore
  shows one function).
- Gemma 4 E4B and FrogNano-4B find the code with grep already (their first edit in the right
  file 75 % and 100 % of the time): explore cost Gemma 4 E4B the rounds it had (6/24 against
  8/12); the hints helped FrogNano-4B a little. The models' code_search follows this.
- No model solved more than one of the feature problems.
- gpt-oss-20b's misses with explore were edits, not the search: an old that occurs in several
  functions (explore shows one), an old with a line's "} " left out sent 8 times, a call whose
  arguments could not be read taken for the answer. With edit's line (which occurrence), the
  file's lines most like an old not found, and such calls sent back, its bugfixes with explore
  were 35 of 36 over the three languages (two repetitions; 40 of 48 before), with grep 34 of 36.
