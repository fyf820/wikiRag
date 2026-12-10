"""Authentication and tool-level permissions for the MCP server.

Supports Bearer token auth with per-tool permission levels.
Read-only tools: search_docs, get_doc, list_collections
Write tools: ingest_url, summarize

Configure via environment variables:
    MCP_AUTH_TOKEN        - required bearer token (if set, all clients must authenticate)
    MCP_AUTH_ALLOW_ANON   - set to "1" to allow unauthenticated read-only access
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

# Current bearer token for the running server instance.
# Set by server.py before starting (from MCP_AUTH_TOKEN env var or CLI arg).
_current_token: str | None = None


def set_current_token(token: str | None) -> None:
    """Set the bearer token for the running server instance."""
    global _current_token
    _current_token = token


def get_current_token() -> str | None:
    """Get the current bearer token."""
    return _current_token


@dataclass(frozen=True)
class AuthConfig:
    """Authentication configuration."""

    token: str | None = None
    allow_anonymous_read: bool = False


def load_auth_config() -> AuthConfig:
    """Load auth config from environment variables."""
    token = os.getenv("MCP_AUTH_TOKEN") or None
    allow_anon = os.getenv("MCP_AUTH_ALLOW_ANON", "0").lower() in {"1", "true", "yes"}
    return AuthConfig(token=token, allow_anonymous_read=allow_anon)


# ---------------------------------------------------------------------------
# Tool-level permission mapping
# ---------------------------------------------------------------------------

# "read" = search_docs, get_doc, list_collections
# "write" = ingest_url, summarize
TOOL_PERMISSIONS: dict[str, str] = {
    "search_docs": "read",
    "get_doc": "read",
    "list_collections": "read",
    "ingest_url": "write",
    "summarize": "write",
}


def tool_requires_write(tool_name: str) -> bool:
    """Return True if the tool requires write permission."""
    return TOOL_PERMISSIONS.get(tool_name, "read") == "write"


# ---------------------------------------------------------------------------
# Token verification
# ---------------------------------------------------------------------------

def verify_token(token: str | None, config: AuthConfig) -> tuple[bool, str | None]:
    """Verify a bearer token against the auth config.

    Returns (ok, reason) where reason is None on success or an error message.
    """
    if config.token is None:
        # No auth configured — allow everything
        return True, None

    if token is None:
        if config.allow_anonymous_read:
            return True, None
        return False, "missing bearer token"

    if token != config.token:
        return False, "invalid bearer token"

    return True, None


def check_tool_permission(
    tool_name: str,
    token: str | None,
    config: AuthConfig,
) -> tuple[bool, str | None]:
    """Check whether a token is allowed to call a given tool.

    Returns (ok, reason).
    """
    ok, reason = verify_token(token, config)
    if not ok:
        return False, reason

    # If anonymous read is allowed and the tool is read-only, no further checks
    if config.allow_anonymous_read and token is None and not tool_requires_write(tool_name):
        return True, None

    # Write tools always require a valid token when auth is configured
    if config.token is not None and token is None and tool_requires_write(tool_name):
        return False, "write tools require authentication"

    return True, None


# ---------------------------------------------------------------------------
# Auth decorator
# ---------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])


def require_auth(tool_name: str) -> Callable[[F], F]:
    """Decorator factory: wrap an MCP tool function with auth + permission checks.

    Usage:
        @require_auth("search_docs")
        async def search_docs(input: SearchDocsInput) -> SearchDocsOutput:
            ...

    The decorator reads the current bearer token (set by server.py via
    set_current_token()) and verifies it against the auth config.
    If the check fails, it raises PermissionError.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            config = load_auth_config()
            token = get_current_token()

            ok, reason = check_tool_permission(tool_name, token, config)
            if not ok:
                raise PermissionError(reason or "authentication failed")

            return await func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
