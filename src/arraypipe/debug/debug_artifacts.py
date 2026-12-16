"""Debug artifact references, snapshots, warm-replay hydration, and snapshot store ABC."""

from __future__ import annotations

import hashlib
import json
import shutil
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from metaclass_registry import AutoRegisterMeta
from polystore.filemanager import FileManager
from python_introspect import dataclass_from_mapping, to_jsonable

from arraypipe.artifacts.kinds import ArtifactType
from arraypipe.artifacts.plans import ArtifactPlan, ArtifactSpecRef
from arraypipe.debug.debug_types import (
    DebugArtifactIdentity,
    DebugArtifactNameKind,
    DebugCursor,
    DebugInvocationParameter,
    DebugStoreManifest,
)
from arraypipe.util.debug_protocols import DebugShapeProvider
from arraypipe.util.vfs_protocol import FileManagerLike


class DebugExecutionContextBase(ABC):
    """Storage-carrying execution context base inspected by artifact hydration."""

    filemanager: FileManagerLike | FileManager


@dataclass(frozen=True)
class DebugArtifactRef(DebugArtifactNameKind):
    """Reference to a debug artifact or preview payload."""

    cursor: DebugCursor
    storage_ref: str
    storage_backend: str | None = None
    preview_ref: str | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    identity: DebugArtifactIdentity | None = None
    content_digest: str | None = None

    def export_vfs_to(
        self, export_root: Path, filemanager: FileManagerLike
    ) -> Path:
        """Export this artifact payload via ``filemanager`` when backed by VFS, else filesystem."""
        if self.storage_backend is None:
            return self.export_filesystem_to(export_root)
        source_path = Path(self.preview_ref or self.storage_ref)
        destination_path = export_root / f"{self.name}{source_path.suffix}"
        export_root.mkdir(parents=True, exist_ok=True)
        payload = filemanager.load(self.storage_ref, self.storage_backend)
        if isinstance(payload, bytes):
            destination_path.write_bytes(payload)
        elif isinstance(payload, str):
            destination_path.write_text(payload, encoding="utf-8")
        else:
            destination_path.write_text(
                json.dumps(payload, default=repr), encoding="utf-8"
            )
        return destination_path

    def export_filesystem_to(self, export_root: Path) -> Path:
        """Export this artifact payload directly from the local filesystem."""
        source_path = Path(self.preview_ref or self.storage_ref)
        if not source_path.exists():
            raise FileNotFoundError(
                f"Debug artifact source does not exist: {source_path}"
            )
        destination_path = export_root / f"{self.name}{source_path.suffix}"
        export_root.mkdir(parents=True, exist_ok=True)
        if source_path.is_dir():
            shutil.copytree(source_path, destination_path, dirs_exist_ok=True)
        else:
            shutil.copy2(source_path, destination_path)
        return destination_path

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", ArtifactType.coerce(self.kind))
        if not self.name:
            raise ValueError("DebugArtifactRef.name cannot be empty.")
        if not self.storage_ref:
            raise ValueError("DebugArtifactRef.storage_ref cannot be empty.")

    @classmethod
    def from_artifact_plan(
        cls,
        *,
        plan: ArtifactPlan,
        cursor: DebugCursor,
    ) -> DebugArtifactRef:
        """Build a metadata-only debug reference from a compiled artifact plan."""

        return cls(
            kind=plan.artifact_type,
            name=plan.name,
            cursor=cursor,
            storage_ref=plan.path,
            storage_backend="memory",
            identity=DebugArtifactIdentity.from_artifact_plan(plan),
        )

    @classmethod
    def from_bound_artifact(
        cls,
        *,
        plan: ArtifactPlan,
        cursor: DebugCursor,
        value: object,
    ) -> DebugArtifactRef:
        """Build a reference carrying shape facts from one bound artifact value."""

        if isinstance(value, DebugShapeProvider):
            shape, dtype = value.debug_shape()
        else:
            shape, dtype = DebugShapeProvider.external_debug_shape(value)
        return replace(
            cls.from_artifact_plan(plan=plan, cursor=cursor),
            shape=shape,
            dtype=dtype,
        )

    def with_content_digest(self, digest: str | None) -> DebugArtifactRef:
        return replace(self, content_digest=digest)

    def for_artifact_ref_artifact_available(
        self, owner: DebugArtifactHydrationContext
    ) -> bool:
        """Handle artifact_ref presence for DebugArtifactHydrationContext.artifact_available."""
        if self.storage_backend is not None:
            return owner.exists_in_storage_or_local(
                self.storage_ref, self.storage_backend
            )
        return Path(self.storage_ref).exists()

    def for_artifact_ref_content_digest(
        self, owner: DebugArtifactHydrationContext
    ) -> str | None:
        """Handle artifact_ref presence for DebugArtifactHydrationContext.content_digest."""
        if self.storage_backend is not None:
            return owner.resolve_vfs_or_local_content_digest(self)
        return owner._local_content_digest(self.storage_ref)

    def for_artifact_ref_content_matches(
        self, owner: DebugArtifactHydrationContext
    ) -> bool:
        """Handle artifact_ref presence for DebugArtifactHydrationContext.content_matches."""
        if self.content_digest is None:
            return True
        return owner.content_digest(self) == self.content_digest

    def for_artifact_ref_matching_snapshot_ref(
        self, snapshot_store: DebugSnapshotStore
    ) -> DebugArtifactRef | None:
        """Handle artifact_ref presence for DebugWarmReplayArtifactReusePlan._matching_snapshot_ref."""
        if self.identity is None:
            return None
        for snapshot_id in reversed(snapshot_store.list_snapshot_ids()):
            snapshot = snapshot_store.read_snapshot(snapshot_id)
            for candidate in snapshot.output_artifact_refs:
                if (
                    _found := candidate.for_candidate_for_artifact_ref_matching_snapshot_ref(
                        self
                    )
                ) is not None:
                    return _found
        return None

    def for_artifact_ref_ref_with_content_digest(
        self, owner: DebugArtifactHydrationContext
    ) -> DebugArtifactRef:
        """Handle artifact_ref presence for DebugArtifactHydrationContext.ref_with_content_digest."""
        if self.content_digest is not None:
            return self
        return self.with_content_digest(owner.content_digest(self))

    def for_artifact_ref_vfs_content_digest(
        self,
        owner: DebugArtifactHydrationContext,
        filemanager: FileManagerLike,
    ) -> str | None:
        """Handle artifact_ref presence for DebugArtifactHydrationContext._vfs_content_digest."""
        if self.storage_backend is None:
            return None
        if not filemanager.exists(self.storage_ref, self.storage_backend):
            return None
        if filemanager.is_dir(self.storage_ref, self.storage_backend):
            source_root = Path(self.storage_ref)
            digest = hashlib.sha256()
            for source_file in filemanager.list_files(
                self.storage_ref, self.storage_backend, recursive=True
            ):
                relative_path = str(Path(source_file).relative_to(source_root))
                digest.update(relative_path.encode("utf-8"))
                payload = filemanager.load(source_file, self.storage_backend)
                digest.update(owner._payload_digest_bytes(payload))
            return digest.hexdigest()
        payload = filemanager.load(self.storage_ref, self.storage_backend)
        return hashlib.sha256(owner._payload_digest_bytes(payload)).hexdigest()

    def for_destination_ref_hydrate(
        self,
        source_ref: DebugArtifactRef,
        source_backend: str,
        owner: DebugArtifactHydrationContext,
    ) -> bool | None:
        """Handle destination_ref presence for DebugArtifactHydrationContext.hydrate."""
        if self.storage_backend is not None:
            return owner.for_owner_for_destination_ref_hydrate(
                source_ref,
                self,
                source_backend=source_backend,
                destination_backend=self.storage_backend,
            )
        return None

    def format_runtime_location(self) -> str:
        """Render the backend-prefixed storage location for plan view rows."""
        backend_prefix = (
            "" if self.storage_backend is None else f"{self.storage_backend}:"
        )
        return f"{backend_prefix}{self.storage_ref}"

    def format_value_type_summary(self) -> str:
        """Render shape and dtype tags for plan view rows."""
        shape = "" if self.shape is None else f" shape={self.shape}"
        dtype = "" if self.dtype is None else f" dtype={self.dtype}"
        return f"{shape}{dtype}".strip()

    def for_ref_with_debug_snapshot(self, row: Any) -> Any:
        """Handle ref presence for ArtifactPlanViewModel.with_debug_snapshot."""
        return (
            row.with_debug_ref(self)
            if self.identity is not None
            and self.identity == DebugArtifactIdentity.from_artifact_plan(row.plan)
            else row
        )

    def for_candidate_for_artifact_ref_matching_snapshot_ref(
        self, caller: DebugArtifactRef
    ) -> DebugArtifactRef | None:
        """Handle candidate presence for DebugArtifactRef.for_artifact_ref_matching_snapshot_ref."""
        if self.identity is None:
            return None
        if caller.identity == self.identity and self.storage_ref != caller.storage_ref:
            return self
        return None

    def for_source_ref_hydrate(
        self, owner: DebugArtifactHydrationContext, destination_ref: DebugArtifactRef
    ) -> bool:
        """Handle source_ref presence for DebugArtifactHydrationContext.hydrate."""
        if (
            self.storage_backend is not None
            and (
                _found := destination_ref.for_destination_ref_hydrate(
                    self, self.storage_backend, owner
                )
            )
            is not None
        ):
            return _found
        if not owner.content_matches(self):
            return False
        return owner._hydrate_local_artifact(
            source_ref=self.storage_ref,
            destination_ref=destination_ref.storage_ref,
        )


@dataclass(frozen=True)
class DebugArtifactRefProjection:
    """Typed debug projection over compiled artifact plans."""

    refs: tuple[DebugArtifactRef, ...] = ()

    @classmethod
    def from_artifact_plans(
        cls,
        *,
        artifact_plans: Mapping[ArtifactSpecRef, ArtifactPlan],
        cursor: DebugCursor,
        artifact_values: Mapping[ArtifactSpecRef, object] | None = None,
    ) -> DebugArtifactRefProjection:
        ArtifactPlan.require_exact_map(
            artifact_plans,
            boundary="Debug artifact plan",
        )
        values = {} if artifact_values is None else artifact_values
        for ref in values:
            if not isinstance(ref, ArtifactSpecRef):
                raise TypeError(
                    "Debug artifact value maps require ArtifactSpecRef keys, "
                    f"got {type(ref).__name__}."
                )
        unknown_value_refs = tuple(ref for ref in values if ref not in artifact_plans)
        if unknown_value_refs:
            raise ValueError(
                "Debug artifact values require selected exact plans; missing plans "
                f"for {unknown_value_refs!r}."
            )
        return cls(
            refs=tuple(
                (
                    DebugArtifactRef.from_bound_artifact(
                        plan=plan,
                        cursor=cursor,
                        value=values[plan.ref()],
                    )
                    if plan.ref() in values
                    else DebugArtifactRef.from_artifact_plan(
                        plan=plan,
                        cursor=cursor,
                    )
                )
                for plan in artifact_plans.values()
            )
        )

    def of_artifact_type(
        self,
        artifact_type: type[ArtifactType],
    ) -> tuple[DebugArtifactRef, ...]:
        resolved_artifact_type = ArtifactType.coerce(artifact_type)
        return tuple(ref for ref in self.refs if ref.kind is resolved_artifact_type)

    @property
    def measurement_refs(self) -> tuple[DebugArtifactRef, ...]:
        return tuple(
            _item
            for ref in self.refs
            for _item in ref.kind.for_is_measurement_artifact_measurement_refs(ref)
        )

    @property
    def relationship_refs(self) -> tuple[DebugArtifactRef, ...]:
        return tuple(
            _item
            for ref in self.refs
            for _item in ref.kind.answer_is_relationship_artifact(ref)
        )


@dataclass(frozen=True, kw_only=True)
class DebugBoundaryState(ABC, metaclass=AutoRegisterMeta):
    """Common cursor/artifact state shared by debug events and snapshots."""

    __registry_key__ = "boundary_kind"
    __skip_if_no_key__ = True
    boundary_kind: ClassVar[str | None] = None

    cursor: DebugCursor
    step_name: str
    callable_name: str | None = None
    axis_id: str | None = None
    input_artifact_refs: tuple[DebugArtifactRef, ...] = ()
    output_artifact_refs: tuple[DebugArtifactRef, ...] = ()
    preview_refs: tuple[DebugArtifactRef, ...] = ()
    measurement_refs: tuple[DebugArtifactRef, ...] = ()
    relationship_refs: tuple[DebugArtifactRef, ...] = ()
    timing_seconds: float | None = None
    exception: str | None = None
    invocation_parameters: tuple[DebugInvocationParameter, ...] = ()


@dataclass(frozen=True)
class DebugSnapshot(DebugBoundaryState):
    """Snapshot metadata for one debug execution boundary."""

    boundary_kind: ClassVar[str] = "snapshot"

    snapshot_id: str
    source_paths: tuple[str, ...] = ()

    def for_snapshot_text_for_snapshot(self) -> str:
        """Format snapshot timing seconds for summary tables."""
        return "" if self.timing_seconds is None else f"{self.timing_seconds:.6f}"

    def formatted_timing_seconds(self) -> str | None:
        """Format snapshot timing seconds with units for timing sections."""
        if self.timing_seconds is None:
            return None
        return f"{self.timing_seconds:.6f}s"


@dataclass(frozen=True)
class DebugWarmReplayArtifactAvailability:
    """Availability result for one warm-replay artifact output."""

    artifact_ref: DebugArtifactRef
    available: bool
    hydrated_from: str | None = None


@dataclass(frozen=True)
class DebugWarmReplayArtifactReusePlan:
    """Nominal validation/hydration plan for skipped warm-replay outputs."""

    artifact_refs: tuple[DebugArtifactRef, ...]
    snapshot_store: DebugSnapshotStore | None = None

    @classmethod
    def from_artifact_plans(
        cls,
        *,
        artifact_plans: Mapping[ArtifactSpecRef, ArtifactPlan],
        cursor: DebugCursor,
        snapshot_store: DebugSnapshotStore | None = None,
    ) -> DebugWarmReplayArtifactReusePlan:
        return cls(
            artifact_refs=DebugArtifactRefProjection.from_artifact_plans(
                artifact_plans=artifact_plans,
                cursor=cursor,
            ).refs,
            snapshot_store=snapshot_store,
        )

    def prepare(
        self, context: object
    ) -> tuple[DebugWarmReplayArtifactAvailability, ...]:
        hydration_context = DebugArtifactHydrationContext.from_execution_context(
            context
        )
        return tuple(
            self._prepare_ref(hydration_context, artifact_ref)
            for artifact_ref in self.artifact_refs
        )

    def require_available(self, context: object) -> None:
        results = self.prepare(context)
        missing = tuple(
            result.artifact_ref for result in results if not result.available
        )
        if missing:
            missing_text = ", ".join(
                f"{ref.kind.value}:{ref.name}@{ref.storage_ref}" for ref in missing
            )
            raise RuntimeError(
                "Warm debug replay cannot skip upstream step because expected "
                f"artifact outputs are unavailable: {missing_text}."
            )

    def _prepare_ref(
        self,
        hydration_context: DebugArtifactHydrationContext,
        artifact_ref: DebugArtifactRef,
    ) -> DebugWarmReplayArtifactAvailability:
        if hydration_context.artifact_available(artifact_ref):
            return DebugWarmReplayArtifactAvailability(artifact_ref, available=True)
        source_ref = self._matching_snapshot_ref(artifact_ref)
        if source_ref is not None and hydration_context.hydrate(
            source_ref=source_ref,
            destination_ref=artifact_ref,
        ):
            return DebugWarmReplayArtifactAvailability(
                artifact_ref,
                available=True,
                hydrated_from=source_ref.storage_ref,
            )
        return DebugWarmReplayArtifactAvailability(artifact_ref, available=False)

    def _matching_snapshot_ref(
        self,
        artifact_ref: DebugArtifactRef,
    ) -> DebugArtifactRef | None:
        if self.snapshot_store is None:
            return None
        return artifact_ref.for_artifact_ref_matching_snapshot_ref(self.snapshot_store)


@dataclass(frozen=True)
class DebugArtifactHydrationContext:
    """Runtime storage context used to hydrate warm replay artifacts."""

    filemanager: FileManagerLike | None = None

    @classmethod
    def from_execution_context(
        cls,
        context: object,
    ) -> DebugArtifactHydrationContext:
        if isinstance(context, DebugExecutionContextBase):
            return cls(filemanager=context.filemanager)
        return cls()

    def exists_in_storage_or_local(
        self,
        storage_ref: str,
        storage_backend: str,
    ) -> bool:
        """Check whether an artifact exists in VFS storage (when bound) or on local disk."""
        if self.filemanager is not None:
            try:
                return self.filemanager.exists(storage_ref, storage_backend)
            except (OSError, LookupError, RuntimeError, TypeError, ValueError):
                return False
        return Path(storage_ref).exists()

    def resolve_vfs_or_local_content_digest(
        self,
        artifact_ref: DebugArtifactRef,
    ) -> str | None:
        """Compute an artifact digest from VFS storage when bound, falling back to local disk."""
        if self.filemanager is not None:
            vfs_digest = self._vfs_content_digest(artifact_ref)
            if vfs_digest is not None:
                return vfs_digest
        return self._local_content_digest(artifact_ref.storage_ref)

    def artifact_available(self, artifact_ref: DebugArtifactRef) -> bool:
        return artifact_ref.for_artifact_ref_artifact_available(self)

    def content_digest(self, artifact_ref: DebugArtifactRef) -> str | None:
        return artifact_ref.for_artifact_ref_content_digest(self)

    def content_matches(self, artifact_ref: DebugArtifactRef) -> bool:
        return artifact_ref.for_artifact_ref_content_matches(self)

    def snapshot_with_content_digests(
        self,
        snapshot: DebugSnapshot,
    ) -> DebugSnapshot:
        return replace(
            snapshot,
            input_artifact_refs=tuple(
                self.ref_with_content_digest(ref)
                for ref in snapshot.input_artifact_refs
            ),
            output_artifact_refs=tuple(
                self.ref_with_content_digest(ref)
                for ref in snapshot.output_artifact_refs
            ),
            preview_refs=tuple(
                self.ref_with_content_digest(ref) for ref in snapshot.preview_refs
            ),
            measurement_refs=tuple(
                self.ref_with_content_digest(ref) for ref in snapshot.measurement_refs
            ),
            relationship_refs=tuple(
                self.ref_with_content_digest(ref) for ref in snapshot.relationship_refs
            ),
        )

    def ref_with_content_digest(
        self,
        artifact_ref: DebugArtifactRef,
    ) -> DebugArtifactRef:
        return artifact_ref.for_artifact_ref_ref_with_content_digest(self)

    def hydrate(
        self,
        *,
        source_ref: DebugArtifactRef,
        destination_ref: DebugArtifactRef,
    ) -> bool:
        return source_ref.for_source_ref_hydrate(self, destination_ref)

    def _hydrate_vfs_artifact(
        self,
        *,
        filemanager: FileManagerLike,
        source_ref: DebugArtifactRef,
        source_backend: str,
        destination_ref: DebugArtifactRef,
        destination_backend: str,
    ) -> bool:
        if not filemanager.exists(source_ref.storage_ref, source_backend):
            return False
        if filemanager.is_dir(source_ref.storage_ref, source_backend):
            return self._hydrate_vfs_directory(
                filemanager=filemanager,
                source_ref=source_ref,
                source_backend=source_backend,
                destination_ref=destination_ref,
                destination_backend=destination_backend,
            )
        payload = filemanager.load(source_ref.storage_ref, source_backend)
        filemanager.save(payload, destination_ref.storage_ref, destination_backend)
        return True

    def _hydrate_vfs_directory(
        self,
        *,
        filemanager: FileManagerLike,
        source_ref: DebugArtifactRef,
        source_backend: str,
        destination_ref: DebugArtifactRef,
        destination_backend: str,
    ) -> bool:
        filemanager.ensure_directory(destination_ref.storage_ref, destination_backend)
        source_root = Path(source_ref.storage_ref)
        destination_root = Path(destination_ref.storage_ref)
        for source_file in filemanager.list_files(
            source_ref.storage_ref,
            source_backend,
            recursive=True,
        ):
            relative_path = Path(source_file).relative_to(source_root)
            payload = filemanager.load(source_file, source_backend)
            filemanager.save(
                payload,
                destination_root / relative_path,
                destination_backend,
            )
        return True

    @staticmethod
    def _hydrate_local_artifact(
        *,
        source_ref: str,
        destination_ref: str,
    ) -> bool:
        source_path = Path(source_ref)
        if not source_path.exists():
            return False
        destination_path = Path(destination_ref)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        if source_path.is_dir():
            shutil.copytree(source_path, destination_path, dirs_exist_ok=True)
        else:
            shutil.copy2(source_path, destination_path)
        return True

    def _vfs_content_digest(self, artifact_ref: DebugArtifactRef) -> str | None:
        if self.filemanager is None:
            return None
        return artifact_ref.for_artifact_ref_vfs_content_digest(
            self, self.filemanager
        )

    @staticmethod
    def _local_content_digest(storage_ref: str) -> str | None:
        path = Path(storage_ref)
        if not path.exists():
            return None
        if path.is_dir():
            digest = hashlib.sha256()
            for child in sorted(path.rglob("*")):
                if not child.is_file():
                    continue
                digest.update(str(child.relative_to(path)).encode("utf-8"))
                digest.update(child.read_bytes())
            return digest.hexdigest()
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _payload_digest_bytes(payload: object) -> bytes:
        if isinstance(payload, bytes):
            return payload
        if isinstance(payload, str):
            return payload.encode("utf-8")
        return json.dumps(payload, sort_keys=True, default=repr).encode("utf-8")

    def for_owner_for_destination_ref_hydrate(
        self,
        source_ref: DebugArtifactRef,
        caller: DebugArtifactRef,
        *,
        source_backend: str,
        destination_backend: str,
    ) -> bool | None:
        """Handle owner presence for DebugArtifactRef.for_destination_ref_hydrate."""
        if self.filemanager is None:
            return None
        if self.content_matches(source_ref) and self._hydrate_vfs_artifact(
            filemanager=self.filemanager,
            source_ref=source_ref,
            source_backend=source_backend,
            destination_ref=caller,
            destination_backend=destination_backend,
        ):
            return True
        return None


class DebugSnapshotStore(ABC, metaclass=AutoRegisterMeta):
    """Store abstraction for debug snapshot metadata."""

    __registry_key__ = "store_kind"
    __skip_if_no_key__ = True
    __registry__: ClassVar[dict[str, type[DebugSnapshotStore]]] = {}

    store_kind: ClassVar[str | None] = None
    debug_session_id: str

    @property
    @abstractmethod
    def manifest_path(self) -> str | Path:
        """Return the storage path for this session's manifest."""

    @abstractmethod
    def snapshot_path(self, snapshot_id: str) -> str | Path:
        """Return the storage path for one snapshot ID."""

    @classmethod
    def registered_types(cls) -> tuple[type[DebugSnapshotStore], ...]:
        return tuple(cls.__registry__.values())

    @abstractmethod
    def _hydration_context(self) -> DebugArtifactHydrationContext:
        """Return the hydration context used to compute content digests."""

    @abstractmethod
    def _ensure_session_dir(self) -> None:
        """Ensure the session directory exists before writing."""

    @abstractmethod
    def _write_json_payload(self, path: Any, payload: Any) -> None:
        """Persist one JSON-serializable mapping at ``path``."""

    @abstractmethod
    def _read_json_payload(self, path: Any) -> Any:
        """Load one decoded JSON mapping from ``path``."""

    def write_snapshot(self, snapshot: DebugSnapshot) -> Any:
        """Write one snapshot and return the concrete storage reference."""
        snapshot = self._hydration_context().snapshot_with_content_digests(snapshot)
        self._ensure_session_dir()
        path = self.snapshot_path(snapshot.snapshot_id)
        self._write_json_payload(path, to_jsonable(snapshot))
        self.write_manifest()
        return path

    def read_snapshot(self, snapshot_id: str) -> DebugSnapshot:
        """Read one snapshot by ID."""
        return dataclass_from_mapping(
            DebugSnapshot,
            self._read_json_payload(self.snapshot_path(snapshot_id)),
        )

    @abstractmethod
    def list_snapshot_ids(self) -> tuple[str, ...]:
        """List snapshot IDs available in this store."""

    def manifest(self) -> DebugStoreManifest:
        return DebugStoreManifest(
            debug_session_id=self.debug_session_id,
            snapshot_ids=tuple(sorted(self.list_snapshot_ids())),
        )

    def write_manifest(self) -> Any:
        """Persist the current manifest and return the concrete storage reference."""
        self._ensure_session_dir()
        self._write_json_payload(self.manifest_path, to_jsonable(self.manifest()))
        return self.manifest_path
