"""Pipelines for arrays."""

__version__ = "0.50.11"

# A child process inherits its parent's application before any kernel module
# loads: kernel modules read the active application while they import.
from arraypipe.application import Application  # noqa: E402

Application.inherit()
