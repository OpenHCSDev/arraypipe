"""Generic, backend-agnostic model-training engine built on arraypipe's L1 kernel."""

from arraypipe.model_training.autograd import BackwardGraph, GradientUpdate, MicrobatchAutograd
from arraypipe.model_training.interrupt import restore_keyboard_interrupt
from arraypipe.model_training.pass_clock import (
    HeldPassStopwatch,
    LivePassClock,
    LivePassStopwatch,
    PassClock,
    PassStopwatch,
)
from arraypipe.model_training.record_history import (
    HistoryExtent,
    HistorySummary,
    HistorySummarySource,
    RecordHistory,
    StepRecord,
)
from arraypipe.model_training.run_directory import (
    ModelRunMetadata,
    ModelRunRole,
    ModelRunSource,
    ModelTraining,
)
from arraypipe.model_training.stage import (
    LiveTrainingStage,
    TrainingStage,
    TrainingStageModule,
    training_stage,
)
from arraypipe.model_training.step_history import (
    StepHistory,
    StepIndexedExtent,
    StepIndexedHistory,
)
from arraypipe.model_training.training_loop import (
    AttemptFailurePolicy,
    NoAttemptFailurePolicy,
    PostStepHookCallback,
    RetryStepControl,
    SkipStepControl,
    SkipStepUpdateControl,
    StopTrainingControl,
    TelemetryEmitCallback,
    TrainingCallback,
    TrainingControlFlow,
    TrainingLoop,
    TrainingLoopCompositionError,
    TrainingLoopState,
)

from arraypipe.model_training.plateau_tracker import (
    HeldOutMetric,
    HeldOutObservation,
    HeldOutSample,
    IneligibleHeldOutObservation,
    NamedHeldOutMetric,
    PairedGain,
    PlateauTracker,
    PrimaryMetric,
)

__all__ = [
    "HeldOutMetric",
    "HeldOutObservation",
    "HeldOutSample",
    "IneligibleHeldOutObservation",
    "NamedHeldOutMetric",
    "PairedGain",
    "PlateauTracker",
    "PrimaryMetric",
    "AttemptFailurePolicy",
    "BackwardGraph",
    "GradientUpdate",
    "HeldPassStopwatch",
    "HistoryExtent",
    "HistorySummary",
    "HistorySummarySource",
    "LivePassClock",
    "LivePassStopwatch",
    "LiveTrainingStage",
    "MicrobatchAutograd",
    "ModelRunMetadata",
    "ModelRunRole",
    "ModelRunSource",
    "ModelTraining",
    "NoAttemptFailurePolicy",
    "PassClock",
    "PassStopwatch",
    "PostStepHookCallback",
    "RecordHistory",
    "RetryStepControl",
    "SkipStepControl",
    "SkipStepUpdateControl",
    "StepHistory",
    "StepIndexedExtent",
    "StepIndexedHistory",
    "StepRecord",
    "StopTrainingControl",
    "TelemetryEmitCallback",
    "TrainingCallback",
    "TrainingControlFlow",
    "TrainingLoop",
    "TrainingLoopCompositionError",
    "TrainingLoopState",
    "TrainingStage",
    "TrainingStageModule",
    "restore_keyboard_interrupt",
    "training_stage",
]
