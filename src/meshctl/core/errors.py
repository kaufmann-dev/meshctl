"""Error types shared by the core package.

Every error carries a stable machine-readable ``code``, a process ``exit_code`` and an
optional ``details`` payload so a front end (CLI, MCP server) can report it verbatim.
"""

from __future__ import annotations

from typing import Any

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INVALID = 3


class MeshctlError(Exception):
    """Base class for all expected meshctl failures."""

    code = "error"
    exit_code = EXIT_ERROR

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready error object."""
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        out.update(self.details)
        return out


class UsageError(MeshctlError):
    """Bad arguments or malformed edit input."""

    code = "usage"
    exit_code = EXIT_USAGE


class NotFoundError(MeshctlError):
    """Missing workspace, revision, selection or file."""

    code = "not_found"


class InvalidMeshError(MeshctlError):
    """The mesh fails the validity gate (init, validate, export)."""

    code = "invalid_mesh"
    exit_code = EXIT_INVALID


class EditRejectedError(MeshctlError):
    """A mutating batch was rejected; nothing was written."""

    code = "edit_rejected"
    exit_code = EXIT_INVALID


class StaleSelectionError(MeshctlError):
    """A named selection's vertex IDs no longer refer to the same vertices."""

    code = "stale_selection"
