# A viewer can post comments

Our stakeholders log in as viewers so they can follow the backlog. They are meant to read only:
the help page says a viewer may not change anything, and comments are for the team (developers,
the scrum master and the product owner).

But a viewer can comment: logged in as a viewer, `POST /api/items/{id}/comments` with
`{"body": "..."}` answers 201 and the comment shows up on the item for everyone.

Expected: a viewer gets 403 with the usual error body (`"code": "forbidden"`) and no comment is
added. Viewers must still be able to read the comments, and the team must still be able to
write them.
