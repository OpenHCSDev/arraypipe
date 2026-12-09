"""Two training stages that read and write files in the model's run directory."""

from __future__ import annotations

import json
from pathlib import Path

from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactBatch
from arraypipe.model_training.stage import training_stage


@training_stage(outputs=("corpus_path",))
def build_corpus(*, artifact_batch: RuntimeArtifactBatch, context, n_docs: int = 3):
    print("running build_corpus")
    run = Path(context.dataset_root)
    docs = [f"document {i} about arraypipe" for i in range(n_docs)]
    corpus = run / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": d}) + "\n" for d in docs))
    return corpus


@training_stage(inputs=("corpus_path",), outputs=("checkpoint_bytes",))
def train_rung(*, artifact_batch: RuntimeArtifactBatch, context, corpus_path, epochs: int = 2):
    print("running train_rung")
    run = Path(context.dataset_root)
    (corpus,) = corpus_path[run.name]
    lines = corpus.read_text().splitlines()
    vocab = sorted({w for line in lines for w in json.loads(line)["text"].split()})
    checkpoint = {"vocab": vocab, "epochs": epochs}
    (run / "checkpoint.json").write_text(json.dumps(checkpoint))
    return len(json.dumps(checkpoint))
