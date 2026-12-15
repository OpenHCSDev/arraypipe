"""Typed requests to leave an invocation and act only after resource teardown."""


class ExecutionControlRequest(RuntimeError):
    """An application-owned, pickleable request for the outer invocation owner.

    Workers retain this exception as data. They never perform its requested
    action; the terminal boundary surfaces it only after cleanup succeeds.
    """
