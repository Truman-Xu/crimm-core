"""Errors, and the record of what a file did not say plainly."""

from dataclasses import dataclass


class CrimmError(Exception):
    """Base class of the errors raised by crimm_core."""


class StructureError(CrimmError, ValueError):
    """The structure cannot be used for what was asked. The message names a remedy."""


@dataclass(frozen=True)
class Issue:
    """Something found, and possibly decided, while handling a structure.

    `code` is stable and meant for programs; `message` is for people.
    """

    code: str
    message: str
    count: int = 1

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"
