"""Generic, backend-agnostic model-training engine built on arraypipe's L1 kernel."""

from arraypipe.model_training.autograd import BackwardGraph, GradientUpdate, MicrobatchAutograd
from arraypipe.model_training.interrupt import restore_keyboard_interrupt
from arraypipe.model_training.pass_clock import (
    HeldPassStopwatch,
    LivePassClock,
    LivePassStopwatch,
    PassClock,
)
from arraypipe.model_training.record_history import (
    HistoryExtent,
    HistorySummary,
    HistorySummarySource,
    RecordHistory,
    StepRecord,
)
from arraypipe.model_training.run_directory import ModelRunMetadata, ModelRunSource, ModelTraining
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

from arraypipe.model_training.calibration_metrics import expected_calibration_error
from arraypipe.model_training.canonical_json import canonical_json, value_digest
from arraypipe.model_training.jsonl_io import (
    as_json_list,
    as_json_object,
    iter_jsonl_numbered_rows,
    iter_jsonl_numbered_values,
    iter_jsonl_rows,
    iter_jsonl_values,
    json_sha256,
    read_jsonl_rows,
    read_jsonl_values,
)
from arraypipe.model_training.startup_timer import StartupPhaseTimer

from arraypipe.model_training.lr_schedule import (
    DEFAULT_ADAMW_BETA1,
    DEFAULT_ADAMW_BETA2,
    ConstantLrSchedule,
    CosineLrSchedule,
    LrSchedulePolicy,
    LrScheduleState,
    WarmupLrSchedule,
    WarmupPeakLrSchedule,
    adam_warmup_fraction,
    adam_warmup_steps,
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
    "StartupPhaseTimer",
    "as_json_list",
    "as_json_object",
    "canonical_json",
    "expected_calibration_error",
    "iter_jsonl_numbered_rows",
    "iter_jsonl_numbered_values",
    "iter_jsonl_rows",
    "iter_jsonl_values",
    "json_sha256",
    "read_jsonl_rows",
    "read_jsonl_values",
    "value_digest",
    "ConstantLrSchedule",
    "CosineLrSchedule",
    "DEFAULT_ADAMW_BETA1",
    "DEFAULT_ADAMW_BETA2",
    "LrSchedulePolicy",
    "LrScheduleState",
    "WarmupLrSchedule",
    "WarmupPeakLrSchedule",
    "adam_warmup_fraction",
    "adam_warmup_steps",
]

from arraypipe.model_training.foreign_types import (
    ForeignPredicate,
    ForeignTypeIs,
    finite_float,
    finite_float_from,
    foreign_exact_check,
    foreign_instance_check,
    foreign_subclass_check,
    parse_finite_float,
)
