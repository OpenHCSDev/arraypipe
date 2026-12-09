"""Two dataset-scoped steps that only read and write files in the run directory."""

from __future__ import annotations

import json
from pathlib import Path

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactBatch
from arraypipe.callable.callable_declarations import DatasetExecutionScope
from arraypipe.pipeline.function_contracts import (
    artifact_outputs,
    execution_scope,
    runtime_bound_parameters,
    runtime_context_parameter,
)


@execution_scope(DatasetExecutionScope())
@runtime_bound_parameters(RuntimeArtifactBatch)
@runtime_context_parameter("context")
@artifact_outputs("token_count")
def build_corpus(*, artifact_batch: RuntimeArtifactBatch, context, n_docs: int = 3):
    run = Path(context.dataset_root)
    docs = [f"document {i} about arraypipe" for i in range(n_docs)]
    (run / "corpus.jsonl").write_text("".join(json.dumps({"text": d}) + "\n" for d in docs))
    return sum(len(d.split()) for d in docs)


@execution_scope(DatasetExecutionScope())
@runtime_bound_parameters(RuntimeArtifactBatch)
@runtime_context_parameter("context")
@artifact_outputs("checkpoint_bytes")
def train_rung(*, artifact_batch: RuntimeArtifactBatch, context, epochs: int = 2):
    run = Path(context.dataset_root)
    lines = (run / "corpus.jsonl").read_text().splitlines()
    vocab = sorted({w for line in lines for w in json.loads(line)["text"].split()})
    checkpoint = {"vocab": vocab, "epochs": epochs}
    (run / "checkpoint.json").write_text(json.dumps(checkpoint))
    return len(json.dumps(checkpoint))
