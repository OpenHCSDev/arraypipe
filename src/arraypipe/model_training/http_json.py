"""Canonical stdlib HTTP byte and JSON request helpers.

Single transport owner for `urllib.request` JSON/byte calls across `serving/`,
`eval/`, `data/`, `practice/`, and `train_offbox/`. Always closes response
handles via a context manager and fails loud when a JSON object is required.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import cast
import urllib.request

from arraypipe.model_training.foreign_types import is_dict, is_list


def http_request_bytes(
    url: str,
    *,
    method: str | None = None,
    data: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> bytes:
    """Send one HTTP request and return the full response body bytes, closing the socket."""
    req = urllib.request.Request(
        url,
        data=data,
        headers=dict(headers) if headers else {},
        method=method,
    )
    if timeout is None:
        with urllib.request.urlopen(req) as resp:
            return resp.read()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_json_value(
    method: str,
    url: str,
    *,
    payload: object | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> object:
    """Send one HTTP JSON request and decode the JSON response value (`{}` on empty body)."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: dict[str, str] = {"Accept": "application/json"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    raw = http_request_bytes(
        url,
        method=method,
        data=body,
        headers=req_headers,
        timeout=timeout,
    ).decode("utf-8")
    return json.loads(raw) if raw.strip() else {}


def http_json(
    method: str,
    url: str,
    *,
    payload: object | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict:
    """Send one HTTP JSON request and return a decoded JSON object dict (fails loud otherwise)."""
    decoded = http_json_value(
        method,
        url,
        payload=payload,
        headers=headers,
        timeout=timeout,
    )
    if not is_dict(decoded):
        raise TypeError(f"expected JSON object from {method} {url}, got {type(decoded).__name__}")
    return cast(dict, decoded)


def http_get_json_list(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> list[object]:
    """Send an HTTP GET expecting a JSON array response (fails loud otherwise)."""
    decoded = http_json_value("GET", url, headers=headers, timeout=timeout)
    if not is_list(decoded):
        raise TypeError(f"expected JSON array from GET {url}, got {type(decoded).__name__}")
    return cast(list[object], decoded)


def http_get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict:
    """Send an HTTP GET expecting a JSON object response."""
    return http_json("GET", url, headers=headers, timeout=timeout)


def http_post_json(
    url: str,
    payload: object,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict:
    """Send an HTTP POST with JSON `payload` expecting a JSON object response."""
    return http_json("POST", url, payload=payload, headers=headers, timeout=timeout)
