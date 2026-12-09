"""Run a two-stage pipeline whose dataset is a run directory, with no image domain.

    python examples/run_directory_app/run.py [RUN_DIR]

Both steps declare ``ReuseRecordedCompletion``: run it twice on the same
RUN_DIR and the second run skips both; edit RUN_DIR/corpus.jsonl and only
``train_rung`` (whose input changed) runs again.

``trainapp`` declares an :class:`~arraypipe.application.Application`, a one-lane
axis family and a run-directory dataset source; its two dataset-scoped steps
build a corpus file and "train" a checkpoint from it. Nothing image-specific is
imported.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import trainapp  # activates TrainApp and the Run axis family
from trainapp.domain import RunDirectorySource
from trainapp.steps import build_corpus, train_rung


from arraypipe.config.pipeline_config import GlobalPipelineConfig, PipelineConfig
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.steps.function_step import FunctionStep

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="trainapp-run-"))
run_dir.mkdir(parents=True, exist_ok=True)
steps = [FunctionStep(func=build_corpus, name="build corpus"), FunctionStep(func=train_rung, name="train rung")]
config = PipelineConfig(dataset_source=RunDirectorySource)
orchestrator = PipelineOrchestrator(run_dir, pipeline_config=config)
orchestrator.initialize()
print("initialized", run_dir)
print(sorted(p.name for p in run_dir.iterdir()))

from arraypipe.progress.types import ProgressExecutionContext, ProgressQueue, set_progress_queue


class ListProgressQueue(ProgressQueue):
    def __init__(self):
        self.events = []

    def put(self, event):
        self.events.append(event)


queue = ListProgressQueue()
set_progress_queue(queue)
bundle = orchestrator.compile_pipelines(steps, resolved_config=GlobalPipelineConfig(num_workers=1, use_threading=True))
print("compiled", type(bundle).__name__)
outcomes = orchestrator.execute_compiled_bundle(
    bundle, max_workers=1, progress_queue=queue,
    progress_context=ProgressExecutionContext(execution_id="trainapp-probe", subject_id=str(run_dir)),
)
print("outcomes", {k: type(v).__name__ for k, v in outcomes.items()})
print("files", sorted(p.name for p in run_dir.iterdir()))
print("checkpoint", (run_dir / "checkpoint.json").read_text()[:200])
print("image modules loaded:", sorted(m for m in sys.modules if m.startswith("arraypipe.artifacts.payload_kinds")))
assert outcomes["run"].__class__.__name__ == "ExecutionSucceeded"
print("IMAGE_FREE_RUN_OK")
