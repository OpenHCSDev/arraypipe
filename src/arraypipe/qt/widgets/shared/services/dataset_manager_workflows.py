"""Code-mode application for the dataset manager: a thin client of the session."""

from __future__ import annotations

from dataclasses import dataclass, field

from formbridge.managers.workflows import ManagerCodeExecutionWorkflow

from arraypipe.session.code_document import DatasetManagerCodeDocumentAuthority
from arraypipe.session.dataset_document import (
    AllDatasetDocumentScope,
    DatasetDocumentScope,
    apply_dataset_document,
)
from arraypipe.session.session import Session


@dataclass(frozen=True, slots=True)
class DatasetManagerCodeWorkflow(ManagerCodeExecutionWorkflow):
    """Applies an edited dataset document to the session."""

    workflow_key = "dataset_manager"
    session: Session
    scope: DatasetDocumentScope = field(default_factory=AllDatasetDocumentScope)

    def migration_namespace(self, code: str, error: Exception) -> dict | None:
        del code, error
        return None

    def apply_namespace(self, namespace) -> bool:
        apply_dataset_document(
            self.session,
            DatasetManagerCodeDocumentAuthority.from_namespace(namespace),
            self.scope,
        )
        return True

    def validate_namespace(self, namespace) -> bool:
        DatasetManagerCodeDocumentAuthority.from_namespace(namespace)
        return True
