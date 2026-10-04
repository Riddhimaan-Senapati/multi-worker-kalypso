# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from urllib.parse import SplitResult, urlsplit


def parse_worker_urls(workers: list[str] | None) -> list[SplitResult] | None:
    """Validate startup worker addresses and return parsed HTTP(S) URLs."""
    if workers is None:
        return None
    if not isinstance(workers, list) or not workers:
        raise ValueError("--workers must contain at least one worker address")
    urls = []
    for address in workers:
        if (
            not isinstance(address, str)
            or not address
            or any(char.isspace() for char in address)
        ):
            raise ValueError(f"Invalid --workers address: {address!r}")
        shorthand = "://" not in address
        try:
            url = urlsplit(f"http://{address}" if shorthand else address)
            port = url.port
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.query
                or url.fragment
                or (shorthand and port is None)
                or (port is not None and not 1 <= port <= 65535)
            ):
                raise ValueError("expected an HTTP(S) URL or host:port address")
        except ValueError as exc:
            raise ValueError(f"Invalid --workers address {address!r}: {exc}") from exc
        urls.append(url)
    return urls
