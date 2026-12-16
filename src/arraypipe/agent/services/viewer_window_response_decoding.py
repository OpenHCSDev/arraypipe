"""Response decoding and shared boundary error definitions for viewer window interactions."""

from __future__ import annotations

import pickle

import zmq


_VIEWER_GATEWAY_ERRORS: tuple[type[Exception], ...] = (
    zmq.ZMQError,
    OSError,
    TimeoutError,
    RuntimeError,
    ValueError,
    pickle.PickleError,
)
_VIEWER_RESPONSE_ERRORS: tuple[type[Exception], ...] = (
    KeyError,
    TypeError,
    ValueError,
    RuntimeError,
)
_VIEWER_BOUNDARY_ERRORS: tuple[type[Exception], ...] = (
    *_VIEWER_GATEWAY_ERRORS,
    *_VIEWER_RESPONSE_ERRORS,
)


