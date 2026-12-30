"""Users and logging in."""

from scrum.auth import Action
from scrum.model import Role, User, normalize_email
from scrum.service.base import ServiceBase, UnknownUserError, allow
from scrum.service.inputs import UserInput
from scrum.store import NotFoundError


class UsersMixin(ServiceBase):
    """The methods of a Service for users and logging in."""

    def login(self, email: str) -> User:
        """Returns the user with the email address, or raises UnknownUserError."""
        try:
            return self.store.user_by_email(email)
        except NotFoundError:
            raise UnknownUserError() from None

    def user(self, id_: int) -> User:
        """Returns the user with the ID. It is what the API uses to find who a session is of."""
        return self.store.user(id_)

    def users(self, actor: User) -> list[User]:
        """Returns every user."""
        allow(actor, Action.READ)
        return self.store.users()

    def create_user(self, actor: User, data: UserInput) -> User:
        """Adds a user. Two users may not share an email address."""
        allow(actor, Action.MANAGE_USERS)
        return self._create_user(data)

    def ensure_owner(self, name: str, email: str) -> tuple[User, bool]:
        """Makes sure the service has a user to start with: if it has none, it adds a product
        owner with the name and address given. It returns the first user and whether it was
        added."""
        if users := self.store.users():
            return users[0], False
        return self._create_user(UserInput(name=name, email=email, role=Role.PRODUCT_OWNER)), True

    def _create_user(self, data: UserInput) -> User:
        u = User(name=data.name.strip(), email=normalize_email(data.email), role=data.role, created_at=self.now())
        u.validate()
        with self._lock:
            return self.store.create_user(u)
