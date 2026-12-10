"""The session state every Session capability reads."""

from __future__ import annotations

from arraypipe.session.execution_batch import ExecutionBatchRuntime
from arraypipe.session.execution_client import ZMQClientService


class SessionState:
    """Declares the state Session builds once and its capability mixins share."""

    batch: ExecutionBatchRuntime
    client: ZMQClientService
