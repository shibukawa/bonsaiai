"""A Scrum team's backlog: products, backlog items, sprints, tasks and users.

The packages are layered: ``model`` (the records and their rules of validity), ``store``
(where they are kept), ``auth`` (sessions and roles), ``service`` (the rules of the backlog),
``report`` (velocity, burndown, summaries) and ``api`` (the HTTP interface). ``server`` puts
them together.
"""
