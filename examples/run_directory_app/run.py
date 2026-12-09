"""Train one model through two stages of arraypipe's model-training domain.

    python examples/run_directory_app/run.py [RUN_DIR]

``trainapp`` declares an :class:`~arraypipe.application.Application`, activates
the :class:`~arraypipe.model_training.run_directory.ModelTraining` axis family and
reads RUN_DIR through :class:`~arraypipe.model_training.run_directory.ModelRunSource`:
one run directory is one model. Its two stages, declared with
:func:`~arraypipe.model_training.stage.training_stage`, build a corpus file and
"train" a checkpoint from it. Nothing image-specific is imported.

Both stages record their completion: run it twice on the same RUN_DIR and the
second run skips both; edit RUN_DIR/corpus.jsonl and only ``train_rung`` (whose
input changed) runs again. The application's function catalog lists both stages.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import trainapp  # activates TrainApp and the ModelTraining axis family
from arraypipe.model_training.run_directory import ModelRunSource
from trainapp.stages.text_model import BuildCorpus, TrainRung


from arraypipe.config.pipeline_config import GlobalPipelineConfig, PipelineConfig
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from arraypipe.steps.function_step import FunctionStep

run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="trainapp-run-"))
run_dir.mkdir(parents=True, exist_ok=True)
steps = [FunctionStep(func=BuildCorpus.step, name="build corpus"), FunctionStep(func=TrainRung.step, name="train rung")]
config = PipelineConfig(dataset_source=ModelRunSource)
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
assert outcomes[run_dir.name].__class__.__name__ == "ExecutionSucceeded"
from arraypipe.callable.application_function_registry import ApplicationFunctionRegistry

catalog = sorted(ApplicationFunctionRegistry.active().load_or_discover_functions())
print("catalog", catalog)
assert catalog == ["text_model_build_corpus", "text_model_train_rung"], catalog
print("IMAGE_FREE_RUN_OK")
