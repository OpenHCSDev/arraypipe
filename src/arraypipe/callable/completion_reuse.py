"""Whether a step's recorded result may stand in for running it again.

A pipeline rerun over the same dataset recomputes every step by default. A
callable that is deterministic in its source, arguments and inputs can declare
:class:`ReuseRecordedCompletion`; the executor then records its result under the
step's output directory and, on a later run whose identity matches, returns the
recorded result without calling it. This is how a multi-stage run resumes after
an interruption: finished stages are skipped, unfinished ones run.
"""

from __future__ import annotations

import hashlib
import inspect
import pickle
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CompletionIdentity:
    """What a recorded result depends on: the callable's source, its arguments and its inputs."""

    function: Callable[..., object]
    arguments: Mapping[str, object]
    inputs: Mapping[str, Mapping[str, tuple[object, ...]]]

    def digest(self) -> str:
        hasher = hashlib.sha256()
        declared = inspect.unwrap(self.function)
        hasher.update(f"{declared.__module__}.{declared.__qualname__}".encode())
        hasher.update(inspect.getsource(declared).encode())
        for name in sorted(self.arguments):
            hasher.update(name.encode())
            hasher.update(pickle.dumps(self.arguments[name]))
        for parameter in sorted(self.inputs):
            hasher.update(parameter.encode())
            for axis_id in sorted(self.inputs[parameter]):
                hasher.update(axis_id.encode())
                for payload in self.inputs[parameter][axis_id]:
                    PayloadDigest.update(hasher, payload)
        return hasher.hexdigest()


class PayloadDigest:
    """Content digest of one input payload: a file reference digests the file's bytes."""

    @staticmethod
    def update(hasher, payload: object) -> None:
        if isinstance(payload, Path):
            PayloadDigest._update_path(hasher, payload)
            return
        hasher.update(pickle.dumps(payload))

    @staticmethod
    def _update_path(hasher, path: Path) -> None:
        hasher.update(str(path).encode())
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    hasher.update(str(child.relative_to(path)).encode())
                    hasher.update(child.read_bytes())
            return
        hasher.update(path.read_bytes())


class CompletionReuse(ABC):
    """How a step treats a result recorded by an earlier run of the same identity."""

    @abstractmethod
    def complete(
        self,
        *,
        identity: CompletionIdentity,
        record_dir: Path,
        compute: Callable[[], object],
    ) -> object:
        """Return the step's result, computing it or reusing a recorded one."""


@dataclass(frozen=True, slots=True)
class RecomputeEveryRun(CompletionReuse):
    """The default: the step runs on every execution."""

    def complete(self, *, identity, record_dir, compute):
        del identity, record_dir
        return compute()


@dataclass(frozen=True, slots=True)
class ReuseRecordedCompletion(CompletionReuse):
    """Skip the step when a result was recorded for the same source, arguments and input contents."""

    def complete(self, *, identity, record_dir, compute):
        record = record_dir / f"{identity.digest()}.pkl"
        if record.is_file():
            return pickle.loads(record.read_bytes())
        result = compute()
        record_dir.mkdir(parents=True, exist_ok=True)
        pending = record.with_suffix(".pending")
        pending.write_bytes(pickle.dumps(result))
        pending.replace(record)
        return result
