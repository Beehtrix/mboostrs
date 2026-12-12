"""The schedule that says when each transitional form goes.

A shim with no removal date is not a migration, it is a second API. Every
entry in :data:`DEPRECATIONS` names the release that introduced it and the
release that removes it, and :func:`warn_deprecated` puts both in the message
the caller sees, so "when does this stop working?" is answered where the
warning is read rather than in a changelog the caller has to go find.

The warnings are ``FutureWarning``, not ``DeprecationWarning``: Python hides
``DeprecationWarning`` outside ``__main__``, and the callers here are library
users writing analysis code, who should be told the first time rather than
after they upgrade and the call disappears.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

__all__ = ["DEPRECATIONS", "Deprecation", "warn_deprecated"]


@dataclass(frozen=True)
class Deprecation:
    """One transitional form, and when it stops working."""

    #: What the caller wrote, e.g. ``"fit.control()"``.
    old: str
    #: What to write instead, e.g. ``"fit.control"``.
    new: str
    #: Why the two forms existed, in one clause.
    reason: str
    #: Release that introduced the shim.
    since: str
    #: Release that removes it.
    removed_in: str

    def message(self) -> str:
        return (
            f"{self.old} is deprecated since mboostrs {self.since} and will be "
            f"removed in {self.removed_in}. Write {self.new}. {self.reason}"
        )


#: Empty since 0.3.0, which removed the 0.2.0 accessor call forms
#: (``fit.control()``, ``fit.offset()``, ``fit.selected(...)``).
DEPRECATIONS: dict[str, Deprecation] = {}


def warn_deprecated(key: str, stacklevel: int = 3) -> None:
    """Emit the ``FutureWarning`` registered under ``key``."""
    warnings.warn(DEPRECATIONS[key].message(), FutureWarning,
                  stacklevel=stacklevel)
