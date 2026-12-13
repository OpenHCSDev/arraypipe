"""Whether a step's recorded result may stand in for running it again.

A pipeline rerun over the same dataset recomputes every step by default. A
callable that is deterministic in its source, arguments and inputs can declare
:class:`ReuseRecordedCompletion`; the executor then records its result under the
step's output directory and, on a later run whose identity matches, returns the
recorded result without calling it. This is how a multi-stage run resumes after
an interruption: finished stages are skipped, unfinished ones run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import pickle
import shutil
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar


@dataclass(frozen=True, slots=True)
class CompletionIdentity:
    """What a recorded result depends on: the callable's source, its arguments and its inputs."""

    function: Callable[..., object]
    arguments: Mapping[str, object]
    inputs: Mapping[str, Mapping[str, tuple[object, ...]]]

    @property
    def declaration(self) -> str:
        """The step's declared callable, by import path: the directory its records live in."""
        declared = inspect.unwrap(self.function)
        return f"{declared.__module__}.{declared.__qualname__}"

    def digest(self) -> str:
        """The data digest plus the source of the callable and of every declaration it was given."""
        hasher = hashlib.sha256()
        self._update_data(hasher)
        declared = inspect.unwrap(self.function)
        hasher.update(inspect.getsource(declared).encode())
        # A closure's behaviour includes what it captured (a class-declared stage's step
        # captures its stage class), so the captured values join the identity.
        arg_digest = ArgumentDigest(hasher)
        for name, value in sorted(inspect.getclosurevars(declared).nonlocals.items()):
            hasher.update(name.encode())
            arg_digest.update(value)
        for name in sorted(self.arguments):
            arg_digest.update_declarations(self.arguments[name])
        return hasher.hexdigest()

    def data_digest(self) -> str:
        """The declaration's import path, the argument values and the input contents: no source."""
        hasher = hashlib.sha256()
        self._update_data(hasher)
        return hasher.hexdigest()

    def _update_data(self, hasher) -> None:
        hasher.update(self.declaration.encode())
        arg_digest = ArgumentDigest(hasher)
        for name in sorted(self.arguments):
            hasher.update(name.encode())
            arg_digest.update_value(self.arguments[name])
        for parameter in sorted(self.inputs):
            hasher.update(parameter.encode())
            for axis_id in sorted(self.inputs[parameter]):
                hasher.update(axis_id.encode())
                for payload in self.inputs[parameter][axis_id]:
                    PayloadDigest.update(hasher, payload)


class IdentityNeutralField:
    """Dataclass field metadata: the field says where a run lives, not what it computes.

    A step argument that is a dataclass digests only its other fields, so moving
    a run to another host or directory (its repository root, its interpreter,
    its output directory) keeps its recorded completions. What such a path
    holds reaches the identity through artifacts, which digest content.
    """

    key: ClassVar[str] = "arraypipe.identity_neutral"
    metadata: ClassVar[Mapping[str, bool]] = MappingProxyType({key: True})


@dataclass(frozen=True, slots=True)
class ArgumentDigest:
    """Digest of one argument: its pickled value and the declarations that give it behaviour.

    A pickled class or instance names its class by import path only, so a step
    that receives a declaration (a stage class, a policy object) would otherwise
    reuse a result recorded before that declaration's code changed. The source of
    every class in the argument's MRO that has source joins the digest. A
    dataclass instance digests its fields, leaving out those declared
    :class:`IdentityNeutralField`.
    """

    hasher: Any

    def update(self, argument: object) -> None:
        self.update_value(argument)
        self.update_declarations(argument)

    def update_value(self, argument: object) -> None:
        self.hasher.update(pickle.dumps(self._identity_value(argument)))

    def update_declarations(self, argument: object) -> None:
        declaration = argument if isinstance(argument, type) else type(argument)
        for klass in declaration.__mro__:
            source = self._declaration_source(klass)
            if source is not None:
                self.hasher.update(f"{klass.__module__}.{klass.__qualname__}".encode())
                self.hasher.update(source.encode())

    @staticmethod
    def _identity_value(argument: object) -> object:
        if isinstance(argument, type) or not dataclasses.is_dataclass(argument):
            return argument
        return (
            f"{type(argument).__module__}.{type(argument).__qualname__}",
            tuple(
                (field.name, getattr(argument, field.name))
                for field in dataclasses.fields(argument)
                if not field.metadata.get(IdentityNeutralField.key)
            ),
        )

    @staticmethod
    def _declaration_source(klass: type) -> str | None:
        """A class's source, or None for classes declared without Python source (builtins, extensions)."""
        if klass.__module__ == "builtins":
            return None
        if inspect.getsourcefile(klass) is None:
            return None
        try:
            return inspect.getsource(klass)
        except OSError:
            return None


class PayloadDigest:
    """Content digest of one payload: a file reference digests the file's bytes.

    A file reference whose file is gone digests as missing, so a result that
    named it no longer matches the digest recorded when it existed. A tuple,
    list or mapping digests each member the same way, so a stage returning
    several files (a checkpoint and its receipt) covers every file's bytes.
    """

    @staticmethod
    def _update_file(hasher, path: Path) -> None:
        with path.open("rb") as stream:
            hashlib.file_digest(stream, lambda: hasher)

    @staticmethod
    def of(payload: object) -> str:
        hasher = hashlib.sha256()
        PayloadDigest.update(hasher, payload)
        return hasher.hexdigest()

    @staticmethod
    def update(hasher, payload: object) -> None:
        if isinstance(payload, Path):
            PayloadDigest._update_path(hasher, payload)
            return
        if isinstance(payload, (tuple, list)):
            hasher.update(f"{type(payload).__qualname__}[{len(payload)}]".encode())
            for member in payload:
                PayloadDigest.update(hasher, member)
            return
        if isinstance(payload, Mapping):
            hasher.update(f"{type(payload).__qualname__}[{len(payload)}]".encode())
            for key in sorted(payload, key=repr):
                hasher.update(pickle.dumps(key))
                PayloadDigest.update(hasher, payload[key])
            return
        hasher.update(pickle.dumps(payload))

    @staticmethod
    def _update_path(hasher, path: Path) -> None:
        hasher.update(str(path).encode())
        if not path.exists():
            hasher.update(b"\0missing")
            return
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    hasher.update(str(child.relative_to(path)).encode())
                    PayloadDigest._update_file(hasher, child)
            return
        PayloadDigest._update_file(hasher, path)


@dataclass(frozen=True, slots=True)
class RecordedCompletion:
    """A step's result, with the digest of what it referred to when it was recorded."""

    result: object
    result_digest: str

    @classmethod
    def of(cls, result: object) -> RecordedCompletion:
        return cls(result=result, result_digest=PayloadDigest.of(result))

    def holds(self) -> bool:
        """Whether the result's files are still the ones recorded: none deleted or rewritten."""
        return PayloadDigest.of(self.result) == self.result_digest


class CompletionReuse(ABC):
    """How a step treats a result recorded by an earlier run of the same identity."""

    def admit_execution(self) -> None:
        """Require invocation-wide evidence before acquiring live resources.

        Record-specific identity and output checks still belong to complete().
        Policies with no preliminary admission requirement do nothing here.
        """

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
class RecordedCompletions:
    """A run's recorded completions: one directory per step declaration, one record per identity.

    Retiring a step clears its records, so its next run computes it again; every
    step consuming its outputs reruns only if those outputs' bytes changed.
    """

    root: Path

    def record(self, identity: CompletionIdentity, key: str) -> Path:
        return self.root / identity.declaration / f"{key}.pkl"

    def retire(self, step: Callable[..., object]) -> None:
        declared = inspect.unwrap(step)
        directory = self.root / f"{declared.__module__}.{declared.__qualname__}"
        if directory.exists():
            shutil.rmtree(directory)


class MissingRecordedCompletionError(RuntimeError):
    """An invocation requiring verified prior output has no usable record."""


class RecordedCompletionPolicy(CompletionReuse):
    """One identity and record location for every recorded-completion policy."""

    def key(self, identity: CompletionIdentity) -> str:
        return identity.digest()

    def _record(self, identity: CompletionIdentity, record_dir: Path) -> Path:
        return RecordedCompletions(record_dir).record(identity, self.key(identity))

    @abstractmethod
    def _compute(self, record: Path, compute: Callable[[], object]) -> object:
        """Handle a computation demanded by this policy."""


class ComputesRecordedCompletion(RecordedCompletionPolicy):
    """Record only a successfully returned result, replacing the file atomically."""

    def _compute(self, record: Path, compute: Callable[[], object]) -> object:
        result = compute()
        record.parent.mkdir(parents=True, exist_ok=True)
        pending = record.with_suffix(".pending")
        pending.write_bytes(pickle.dumps(RecordedCompletion.of(result)))
        pending.replace(record)
        return result


class FindsRecordedCompletion(RecordedCompletionPolicy):
    """Reuse a matching record only while all its result contents still hold."""

    def complete(self, *, identity, record_dir, compute):
        record = self._record(identity, record_dir)
        if record.is_file():
            recorded = pickle.loads(record.read_bytes())
            if recorded.holds():
                return recorded.result
        return self._compute(record, compute)


@dataclass(frozen=True, slots=True)
class ReuseRecordedCompletion(FindsRecordedCompletion, ComputesRecordedCompletion):
    """Reuse matching source/arguments/inputs, or compute and record the result.

    Deleted or rewritten result files invalidate the recorded completion.
    """


@dataclass(frozen=True, slots=True)
class RecomputeRecordedCompletion(ComputesRecordedCompletion):
    """Run even when a valid record exists, then record the successful result."""

    def complete(self, *, identity, record_dir, compute):
        return self._compute(self._record(identity, record_dir), compute)


@dataclass(frozen=True, slots=True)
class RequireRecordedCompletion(FindsRecordedCompletion):
    """Use verified prior outputs; never execute an excluded producer."""

    def _compute(self, record: Path, compute: Callable[[], object]) -> object:
        raise MissingRecordedCompletionError(
            f"A matching valid completion is required: {record}. "
            "Run the required producer before selecting its consumer."
        )


@dataclass(frozen=True, slots=True)
class ReuseWhileInputsUnchanged(ReuseRecordedCompletion):
    """Reuse a recorded result until the step's arguments or input contents change.

    For steps whose runs are too costly to repeat on a code edit, such as model
    training: editing the step's source, or a class it was given, keeps its
    records. Changed upstream outputs, changed arguments, deleted or rewritten
    result files, or a retired step still run it again.
    """

    def key(self, identity: CompletionIdentity) -> str:
        return identity.data_digest()
