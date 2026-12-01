"""Runtime guard that keeps policies away from latent subject state.

The session runner wraps every call into a policy in ``policy_context()``.
While that context is active, any read of a guarded attribute (latent skill,
fatigue, shortcut propensity, true parameters) raises ``LatentAccessError``.
The oracle baseline is constructed with an explicit ground-truth handle and
reads it through ``ground_truth_access()``, which is the only sanctioned way
around the guard.
"""

from __future__ import annotations

import contextlib
import contextvars

_policy_active: contextvars.ContextVar[bool] = contextvars.ContextVar("policy_active", default=False)
_oracle_access: contextvars.ContextVar[bool] = contextvars.ContextVar("oracle_access", default=False)


class LatentAccessError(RuntimeError):
    """A policy tried to read latent (ground-truth) state."""


def check_latent_access(what: str) -> None:
    if _policy_active.get() and not _oracle_access.get():
        raise LatentAccessError(f"policy attempted to read latent state: {what}")


@contextlib.contextmanager
def policy_context():
    token = _policy_active.set(True)
    try:
        yield
    finally:
        _policy_active.reset(token)


@contextlib.contextmanager
def ground_truth_access():
    token = _oracle_access.set(True)
    try:
        yield
    finally:
        _oracle_access.reset(token)
