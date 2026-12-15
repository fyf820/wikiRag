"""Safety controls for MCP server write tools.

This module provides:
- URL/host allowlist enforcement
- SSRF protections (scheme, private/reserved IP blocking, redirect checks)
- bounded fetch (timeout, max bytes, redirect limit)
- structured error codes and lightweight audit logging

No network fetch should happen before URL policy checks pass.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from . import config

LOGGER = logging.getLogger("rag_agent.mcp")


class McpToolError(ValueError):
    """Structured tool error surfaced to MCP clients."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(f"{code}: {message}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


def audit_event(tool: str, outcome: str, **fields: Any) -> None:
    """Emit a structured audit log entry. Never log secrets or full document text."""
    safe_fields: dict[str, Any] = {}
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            # avoid logging full URL query secrets in production; keep URL but this is a demo guard
            safe_fields[key] = value
        else:
            safe_fields[key] = str(value)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": "mcp_tool_audit",
        "tool": tool,
        "outcome": outcome,
        **safe_fields,
    }
    LOGGER.info("mcp_audit %s", json.dumps(record, ensure_ascii=False, sort_keys=True))


def _is_blocked_ip(ip: ipaddress._BaseAddress) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _host_matches_allowlist(host: str, allowlist: set[str]) -> bool:
    host = host.lower().rstrip(".")
    if not host or not allowlist:
        return False
    for allowed in allowlist:
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


def _block_private_networks() -> bool:
    return os.getenv("MCP_INGEST_BLOCK_PRIVATE_NETWORKS", "1").lower() in {"1", "true", "yes"}


def _max_bytes() -> int:
    return int(os.getenv("MCP_INGEST_MAX_BYTES", str(config.INGEST_MAX_BYTES)))


def _timeout_seconds() -> int:
    return int(os.getenv("MCP_INGEST_TIMEOUT_SECONDS", str(config.INGEST_TIMEOUT_SECONDS)))


def _max_redirects() -> int:
    return int(os.getenv("MCP_INGEST_MAX_REDIRECTS", str(config.INGEST_MAX_REDIRECTS)))


def validate_ingest_url(url: str) -> str:
    """Validate URL policy before any network access. Returns normalized URL string."""
    try:
        parsed = urllib.parse.urlsplit(url)
    except Exception as exc:  # noqa: BLE001
        raise McpToolError("invalid_url", "URL could not be parsed") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise McpToolError("invalid_url_scheme", "Only http/https URLs are allowed", details={"scheme": scheme})

    if not parsed.hostname:
        raise McpToolError("invalid_url_host", "URL must include a hostname")

    host = parsed.hostname.lower().rstrip(".")
    if parsed.username or parsed.password:
        raise McpToolError("invalid_url_credentials", "URLs with embedded credentials are not allowed")

    allowlist = config.ingest_allowlist()
    if not _host_matches_allowlist(host, allowlist):
        raise McpToolError(
            "url_not_allowlisted",
            "URL host is not in MCP_INGEST_ALLOWLIST",
            details={"host": host},
        )

    if host in {"localhost", "localhost.localdomain"} and _block_private_networks():
        raise McpToolError("blocked_private_network", "Localhost URLs are not allowed", details={"host": host})

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and _block_private_networks() and _is_blocked_ip(ip):
        raise McpToolError("blocked_private_network", "Private/reserved IP targets are not allowed", details={"host": host})

    if _block_private_networks():
        try:
            addrinfos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise McpToolError("dns_resolution_failed", "Host could not be resolved", details={"host": host}) from exc
        resolved: list[str] = []
        for _family, _type, _proto, _canonname, sockaddr in addrinfos:
            ip_str = sockaddr[0]
            resolved.append(ip_str)
            try:
                ip_obj = ipaddress.ip_address(ip_str)
            except ValueError:
                continue
            if _is_blocked_ip(ip_obj):
                raise McpToolError(
                    "blocked_private_network",
                    "Host resolves to a private/reserved IP address",
                    details={"host": host},
                )
        if not resolved:
            raise McpToolError("dns_resolution_failed", "Host did not resolve to an address", details={"host": host})

    normalized = urllib.parse.urlunsplit((scheme, parsed.netloc, parsed.path or "/", parsed.query, ""))
    return normalized


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        return None


def fetch_url_text(url: str) -> tuple[str, str]:
    """Fetch URL with manual redirect handling and size limits.

    Returns (final_url, html_text). Raises McpToolError on policy/size/network failures.
    """
    current = validate_ingest_url(url)
    opener = urllib.request.build_opener(_NoRedirect)
    max_bytes = _max_bytes()
    timeout = _timeout_seconds()
    max_redirects = _max_redirects()

    for _ in range(max_redirects + 1):
        request = urllib.request.Request(current, headers={"User-Agent": "ragAgent-mcp-ingest/0.1"})
        try:
            with opener.open(request, timeout=timeout) as response:
                status = getattr(response, "status", response.getcode())
                if status in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location")
                    if not location:
                        raise McpToolError("redirect_missing_location", "Redirect response missing Location header")
                    current = validate_ingest_url(urllib.parse.urljoin(current, location))
                    continue

                content_length = response.headers.get("Content-Length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            raise McpToolError(
                                "content_too_large",
                                "Response exceeds MCP_INGEST_MAX_BYTES",
                                details={"max_bytes": max_bytes},
                            )
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise McpToolError(
                            "content_too_large",
                            "Response exceeds MCP_INGEST_MAX_BYTES",
                            details={"max_bytes": max_bytes},
                        )
                    chunks.append(chunk)

                raw = b"".join(chunks)
                charset = response.headers.get_content_charset() or "utf-8"
                try:
                    text = raw.decode(charset, errors="replace")
                except LookupError:
                    text = raw.decode("utf-8", errors="replace")
                return current, text
        except McpToolError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308}:
                location = exc.headers.get("Location") if exc.headers else None
                if not location:
                    raise McpToolError("redirect_missing_location", "Redirect response missing Location header")
                current = validate_ingest_url(urllib.parse.urljoin(current, location))
                continue
            raise McpToolError("fetch_http_error", "URL fetch failed", details={"status": exc.code}) from exc
        except urllib.error.URLError as exc:
            raise McpToolError("fetch_network_error", "URL fetch failed") from exc
        except TimeoutError as exc:
            raise McpToolError("fetch_timeout", "URL fetch timed out") from exc
        except Exception as exc:  # noqa: BLE001
            raise McpToolError("fetch_failed", "URL fetch failed") from exc

    raise McpToolError("too_many_redirects", "Too many redirects", details={"max_redirects": max_redirects})
