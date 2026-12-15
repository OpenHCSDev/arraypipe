"""A training process stops on SIGINT or SIGTERM through its `finally` blocks, however it was started."""

from __future__ import annotations

import os
import signal
import sys
import threading
from dataclasses import dataclass
from typing import NoReturn


def restore_keyboard_interrupt() -> None:
    """Install the SIGINT handler even when the process started with SIGINT ignored. Every
    `train_offbox` process does it at import.

    `nohup cmd &` from a non-interactive shell (every pod launch script) starts `cmd` with SIGINT
    and SIGQUIT ignored, and Python only installs its KeyboardInterrupt handler over a default
    disposition. An interrupt then cannot stop the run: the only way out is SIGTERM, which skips
    every `finally` (accepted-snapshot flush, loop-controller restore, worker shutdown). Child
    processes inherit a handled disposition, so they stop on SIGINT too."""
    signal.signal(signal.SIGINT, _interrupt_on_sigint)
    sys.unraisablehook = _redeliver_swallowed_stop


@dataclass
class _RaisedStop:
    """The last stop a signal handler raised: that exact exception object, and its signal."""

    exception: BaseException | None = None
    signum: int = 0


_raised = _RaisedStop()
_report_unraisable = sys.unraisablehook
_RESEND_AFTER_S = 0.05


def _stop(exception: BaseException, signum: int) -> NoReturn:
    _raised.exception, _raised.signum = exception, signum
    raise exception


def _interrupt_on_sigint(signum: int, frame: object) -> NoReturn:
    del frame
    _stop(KeyboardInterrupt(), signum)


def _exit_on_sigterm(signum: int, frame: object) -> NoReturn:
    del frame
    _stop(SystemExit(128 + signum), signum)


def _redeliver_swallowed_stop(unraisable: sys.UnraisableHookArgs) -> None:
    """Send a stop the interpreter swallowed again, after reporting it as usual.

    A signal handler raises in whatever Python code is running. When that is a weakref callback, a
    finalizer or `__del__`, the interpreter prints "Exception ignored ..." and carries on: on
    2026-12-09 a Ctrl-C landed in torch dynamo's `ExactWeakKeyDictionary` callback and Stage 0b kept
    training and compiling for two more minutes. The swallowed exception is recognized by identity
    with the one our handler raised, so no other exception is ever mistaken for a stop. Any way of
    raising the signal from inside this hook (`signal.raise_signal`, `_thread.interrupt_main`) runs
    its handler here, where it is swallowed again, so another thread sends it once the hook has
    returned. If that lands in a callback too, this hook sends it again, until it reaches code that
    can stop the run."""
    _report_unraisable(unraisable)
    if unraisable.exc_value is _raised.exception:
        resend = threading.Timer(_RESEND_AFTER_S, os.kill, (os.getpid(), _raised.signum))
        resend.daemon = True
        resend.start()


def stop_cleanly_on_sigterm() -> None:
    """Turn SIGTERM into `SystemExit` in a training process, so a stop runs every `finally`.

    SIGTERM is what `timeout`, the container runtime and our stop path send. Its default action ends
    the process at once: the accepted snapshot's pending write is never flushed and the loop
    controller is never restored. Installed only where training runs (`StageCliSpec.parse_args` and the
    `cuda_accel` wrapper):
    a launcher that waits on a stage subprocess would turn the exit into `subprocess.run` killing
    that child with SIGKILL, which is the outcome this avoids."""
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
