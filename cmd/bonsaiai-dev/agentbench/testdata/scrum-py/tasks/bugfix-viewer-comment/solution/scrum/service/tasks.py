"""The tasks of an item, and the comments on it."""

from scrum.auth import Action
from scrum.model import Comment, Status, Task, User
from scrum.service.base import ConflictError, ServiceBase, allow
from scrum.service.inputs import TaskInput, TaskPatch


class TasksMixin(ServiceBase):
    """The methods of a Service for tasks."""

    def tasks(self, actor: User, item_id: int) -> list[Task]:
        """Returns the tasks of an item."""
        allow(actor, Action.READ)
        self.store.item(item_id)
        return self.store.tasks(item_id)

    def create_task(self, actor: User, item_id: int, data: TaskInput) -> Task:
        """Adds a task to an item that is not removed."""
        allow(actor, Action.MANAGE_TASKS)
        with self._lock:
            it = self.store.item(item_id)
            if it.status == Status.REMOVED:
                raise ConflictError(f"item {item_id} is removed")
            t = Task(item_id=item_id, title=data.title.strip(), remaining=data.remaining)
            t.validate()
            return self.store.create_task(t)

    def update_task(self, actor: User, id_: int, patch: TaskPatch) -> Task:
        """Changes a task."""
        allow(actor, Action.MANAGE_TASKS)
        with self._lock:
            t = self.store.task(id_)
            if patch.title is not None:
                t.title = patch.title.strip()
            if patch.remaining is not None:
                t.remaining = patch.remaining
            if patch.done is not None:
                t.done = patch.done
                if t.done and patch.remaining is None:
                    t.remaining = 0
            t.validate()
            self.store.update_task(t)
            return t

    def delete_task(self, actor: User, id_: int) -> None:
        """Deletes a task."""
        allow(actor, Action.MANAGE_TASKS)
        with self._lock:
            self.store.delete_task(id_)


class CommentsMixin(ServiceBase):
    """The methods of a Service for comments."""

    def comments(self, actor: User, item_id: int) -> list[Comment]:
        """Returns the comments on an item, oldest first."""
        allow(actor, Action.READ)
        self.store.item(item_id)
        return self.store.comments(item_id)

    def add_comment(self, actor: User, item_id: int, body: str) -> Comment:
        """Adds a comment by ``actor`` to an item that is not removed."""
        allow(actor, Action.COMMENT)
        with self._lock:
            it = self.store.item(item_id)
            if it.status == Status.REMOVED:
                raise ConflictError(f"item {item_id} is removed")
            c = Comment(item_id=item_id, author_id=actor.id, body=body.strip(), created_at=self.now())
            c.validate()
            return self.store.create_comment(c)
