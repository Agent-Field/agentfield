"""
Guarded downloads for media URLs.

Media outputs (audio, image, file, video) can carry a URL that a provider
response or a caller supplies. Fetching such a URL unguarded lets it reach
internal addresses or stream an unbounded body into memory. This module is the
single place that enforces the policy:

* https only; localhost and IP literals in private, loopback, link-local,
  reserved, multicast or unspecified ranges are refused. Non-dotted IPv4 forms
  (``2130706433``, ``0x7f000001``, ``127.1``) are parsed the same way the OS
  resolves them, so they are caught too;
* every redirect hop is checked the same way (redirects are followed by hand,
  never by the HTTP client);
* the body is streamed and capped at ``max_bytes``;
* one deadline covers all hops and the body read (checked before each request
  and between chunks; a single blocked socket read can still overrun it by up
  to the per-request timeout);
* query strings and fragments are never placed in error messages.

Host names are not resolved, so a DNS name that points at a private address is
not caught here. That gap is documented in the PR and not solved by this module.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from typing import List, Optional, Union
from urllib.parse import urljoin, urlparse

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_REDIRECTS = 3
_CHUNK_SIZE = 64 * 1024
_REDIRECT_STATUSES = (301, 302, 303, 307, 308)
# Carrier-grade NAT shared space (RFC 6598). Not flagged as private by ipaddress,
# but often routes to internal infrastructure.
_CGNAT_V4 = ipaddress.ip_network("100.64.0.0/10")


def redact_url(url: str) -> str:
    """Return *url* without credentials, query or fragment, for messages."""
    parsed = urlparse(url)
    netloc = parsed.netloc.rpartition("@")[2]
    return f"{parsed.scheme}://{netloc}{parsed.path}"


def _parse_host_as_ip(
    host: str,
) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    """Return the IP a host literal names, or None if it is a DNS name.

    ``ipaddress`` only accepts dotted-quad IPv4. The OS also accepts shorthand,
    hex and decimal forms, so those are parsed with ``inet_aton`` to close the
    bypass ``https://2130706433/`` -> 127.0.0.1.
    """
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def assert_safe_download_url(url: str, *, purpose: str = "media") -> None:
    """Raise ``RuntimeError`` unless *url* is a public https URL."""
    parsed_url = urlparse(url)
    label = redact_url(url)
    if parsed_url.scheme != "https":
        raise RuntimeError(
            f"Refusing to download {purpose} from non-HTTPS URL: {label}"
        )

    hostname = parsed_url.hostname
    if not hostname:
        raise RuntimeError(f"Refusing to download {purpose} from invalid URL: {label}")

    normalized_host = hostname.lower().rstrip(".")
    if normalized_host in {"localhost", "0.0.0.0"}:
        raise RuntimeError(f"Refusing to download {purpose} from localhost: {label}")

    address = _parse_host_as_ip(normalized_host)
    if address is None:
        return

    if (
        address.is_private
        or address.is_loopback
        or (address.version == 4 and address in _CGNAT_V4)
        or address.is_link_local
        or address.is_unspecified
        or address.is_reserved
        or address.is_multicast
    ):
        raise RuntimeError(f"Refusing to download {purpose} from private IP: {label}")


def fetch_bytes(
    url: str,
    *,
    max_bytes: int,
    purpose: str = "media",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
) -> bytes:
    """Download *url* under the guards above and return its body.

    Raises:
        ImportError: if ``requests`` is not installed.
        RuntimeError: on a refused URL, an oversized body, too many redirects,
            a redirect without Location, or the overall deadline passing.
        requests.exceptions.HTTPError: on a non-2xx response (same as
            ``raise_for_status``).
        requests.exceptions.RequestException: on transport failures.
    """
    try:
        import requests
    except ImportError:
        raise ImportError(
            "URL download requires requests: pip install requests"
        ) from None

    deadline = time.monotonic() + timeout
    current = url
    last_hop = url

    def _remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise RuntimeError(
                f"{purpose.capitalize()} download from {redact_url(current)} "
                f"did not finish within {timeout} seconds"
            )
        return left

    for _ in range(max_redirects + 1):
        assert_safe_download_url(current, purpose=purpose)
        response = requests.get(
            current, timeout=_remaining(), stream=True, allow_redirects=False
        )
        try:
            if response.status_code in _REDIRECT_STATUSES:
                location = response.headers.get("Location")
                if not location:
                    raise RuntimeError(
                        f"{purpose.capitalize()} redirect from "
                        f"{redact_url(current)} has no Location"
                    )
                last_hop = current
                current = urljoin(current, location)
                continue

            if response.status_code != 200:
                # 206 Partial Content would otherwise pass raise_for_status and
                # yield a truncated body as if it were the whole file.
                response.raise_for_status()
                raise RuntimeError(
                    f"{purpose.capitalize()} download from {redact_url(current)} "
                    f"returned HTTP {response.status_code}, expected 200"
                )

            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    declared: Optional[int] = int(content_length)
                except ValueError:
                    declared = None
                if declared is not None and declared > max_bytes:
                    raise RuntimeError(
                        f"{purpose.capitalize()} too large ({declared} bytes, "
                        f"limit {max_bytes})"
                    )

            chunks: List[bytes] = []
            total = 0
            for chunk in response.iter_content(_CHUNK_SIZE):
                _remaining()
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(
                        f"{purpose.capitalize()} exceeded {max_bytes} byte limit"
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            response.close()

    raise RuntimeError(
        f"{purpose.capitalize()} redirected more than {max_redirects} times "
        f"(last hop: {redact_url(last_hop)})"
    )
