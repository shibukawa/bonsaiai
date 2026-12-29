"""What each role may do."""

from enum import StrEnum

from scrum.model import Role, User


class Action(StrEnum):
    """Something a user may or may not be allowed to do."""

    READ = "read"  # see products, backlogs, sprints and reports
    CHANGE_STATUS = "change_status"  # move an item along the workflow
    MANAGE_TASKS = "manage_tasks"  # add, change and delete an item's tasks
    COMMENT = "comment"  # comment on an item
    MANAGE_SPRINTS = "manage_sprints"  # create, change, start and close sprints, plan them
    MANAGE_ITEMS = "manage_items"  # create and change items, estimate and assign them
    RANK_ITEMS = "rank_items"  # move an item in the backlog
    REMOVE_ITEMS = "remove_items"  # take an item out of the backlog
    MANAGE_PRODUCT = "manage_product"  # create, change and delete products
    MANAGE_USERS = "manage_users"  # add users


_VIEWER = frozenset({Action.READ})
_DEVELOPER = _VIEWER | {Action.CHANGE_STATUS, Action.MANAGE_TASKS, Action.COMMENT}
_SCRUM_MASTER = _DEVELOPER | {Action.MANAGE_SPRINTS}
_PRODUCT_OWNER = frozenset(Action)

# What each role may do. Each role may do what the one below it may.
_GRANTS: dict[str, frozenset[Action]] = {
    Role.VIEWER: _VIEWER,
    Role.DEVELOPER: _DEVELOPER,
    Role.SCRUM_MASTER: _SCRUM_MASTER,
    Role.PRODUCT_OWNER: _PRODUCT_OWNER,
}

_ROLE_NAMES = {
    Role.PRODUCT_OWNER: "product owner",
    Role.SCRUM_MASTER: "scrum master",
    Role.DEVELOPER: "developer",
    Role.VIEWER: "viewer",
}

_DESCRIPTIONS = {
    Action.READ: "read the backlog",
    Action.CHANGE_STATUS: "change an item's status",
    Action.MANAGE_TASKS: "change tasks",
    Action.COMMENT: "comment",
    Action.MANAGE_SPRINTS: "manage sprints",
    Action.MANAGE_ITEMS: "change items",
    Action.RANK_ITEMS: "rank items",
    Action.REMOVE_ITEMS: "remove items",
    Action.MANAGE_PRODUCT: "manage products",
    Action.MANAGE_USERS: "add users",
}


class ForbiddenError(Exception):
    """A user may not do what they asked."""


def can(role: str, action: Action) -> bool:
    """Whether a user with the role may do the action."""
    return action in _GRANTS.get(role, frozenset())


def require(user: User, action: Action) -> None:
    """Raises ForbiddenError unless the user may do the action."""
    if not can(user.role, action):
        who = _ROLE_NAMES.get(user.role, "user without a role")
        raise ForbiddenError(f"a {who} may not {_DESCRIPTIONS[action]}")
