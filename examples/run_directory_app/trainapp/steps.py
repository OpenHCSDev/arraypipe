"""Two dataset-scoped steps that only read and write files in the run directory."""

from __future__ import annotations

import json
from pathlib import Path

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactBatch
from arraypipe.callable.callable_declarations import DatasetExecutionScope
from arraypipe.callable.completion_reuse import ReuseRecordedCompletion
from arraypipe.pipeline.function_contracts import (
    artifact_inputs,
    artifact_outputs,
    completion_reuse,
    execution_scope,
    runtime_bound_parameters,
    runtime_context_parameter,
)


@completion_reuse(ReuseRecordedCompletion())
@execution_scope(DatasetExecutionScope())
@runtime_bound_parameters(RuntimeArtifactBatch)
@runtime_context_parameter("context")
@artifact_outputs("corpus_path")
def build_corpus(*, artifact_batch: RuntimeArtifactBatch, context, n_docs: int = 3):
    print("running build_corpus")
    run = Path(context.dataset_root)
    docs = [f"document {i} about arraypipe" for i in range(n_docs)]
    corpus = run / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": d}) + "\n" for d in docs))
    return corpus


@completion_reuse(ReuseRecordedCompletion())
@execution_scope(DatasetExecutionScope())
@runtime_bound_parameters(RuntimeArtifactBatch)
@runtime_context_parameter("context")
@artifact_inputs("corpus_path")
@artifact_outputs("checkpoint_bytes")
def train_rung(*, artifact_batch: RuntimeArtifactBatch, context, corpus_path, epochs: int = 2):
    print("running train_rung")
    run = Path(context.dataset_root)
    (corpus,) = corpus_path["run"]
    lines = corpus.read_text().splitlines()
    vocab = sorted({w for line in lines for w in json.loads(line)["text"].split()})
    checkpoint = {"vocab": vocab, "epochs": epochs}
    (run / "checkpoint.json").write_text(json.dumps(checkpoint))
    return len(json.dumps(checkpoint))
