"""One lifetime for an MCP client session and its stdio transport."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import sys
from typing import TextIO

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.message import SessionMessage

logger = logging.getLogger(__name__)


class StdioClientSession(ClientSession):
    """Keep transport streams alive until its I/O tasks finish.

    ClientSession owns and closes its stream arguments. Give it clones so that
    session shutdown cannot close the transport's receive owner. After the
    session exits, drain trailing protocol messages while stdio closes stdin,
    waits for the child, and closes its streams. Transport and parse errors
    still propagate.
    """

    @staticmethod
    async def _drain_after_session(
        stream: MemoryObjectReceiveStream[SessionMessage | Exception],
    ) -> None:
        async with stream:
            async for message in stream:
                if isinstance(message, Exception):
                    raise message
                logger.debug("MCP message during stdio shutdown: %s", message.message)

    @classmethod
    @asynccontextmanager
    async def transport(
        cls,
        parameters: StdioServerParameters,
        *,
        errlog: TextIO = sys.stderr,
    ) -> AsyncIterator[
        tuple[
            MemoryObjectReceiveStream[SessionMessage | Exception],
            MemoryObjectSendStream[SessionMessage],
        ]
    ]:
        """Supply session-owned stream clones and retain transport ownership.

        Construct the session inside this context. Its inherited ClientSession
        constructor accepts the complete MCP client option surface.
        """
        async with anyio.create_task_group() as closing:
            async with stdio_client(parameters, errlog=errlog) as (read, write):
                closing_read = read.clone()
                try:
                    async with read.clone() as client_read, write.clone() as client_write:
                        yield client_read, client_write
                finally:
                    closing.start_soon(cls._drain_after_session, closing_read)
