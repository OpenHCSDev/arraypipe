"""Callable contracts, catalog modules, completion reuse, and dataset-scoped DAG stages."""

from __future__ import annotations

from python_introspect.public_api import lazy_exports

__all__ = list(
    lazy_exports(
        globals(),
        {
            ".dataset_stage": (
                "STAGE_CONTEXT_PARAMETER",
                "DatasetStage",
                "DatasetStageModule",
                "LiveDatasetStage",
                "dataset_stage",
            ),
        },
    )
)
