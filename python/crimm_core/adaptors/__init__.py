"""Hand a finished topology or system to another program.

Each module here owns the limits and conventions of one program, and imports that program
only when it is used.
"""

from collections.abc import Callable
from dataclasses import dataclass

from ..errors import StructureError
from ..review import Finding, Review


@dataclass(frozen=True)
class Adaptor:
    """Extra checks for one output method. Filters return a Finding or None.

    `issues` lists only these checks; `review` includes all preparation findings as well.
    Extending an adaptor never changes the original or relaxes preparation requirements.
    """

    name: str
    task: str
    filters: tuple[Callable[..., Finding | None], ...] = ()

    def issues(self, prep) -> list[Finding]:
        if prep.review.task != self.task:
            raise StructureError(f"{self.name} requires a {self.task} preparation")
        return [issue for check in self.filters if (issue := check(prep)) is not None]

    def review(self, prep) -> Review:
        result = prep.review.copy()
        result.findings.extend(self.issues(prep))
        return result
