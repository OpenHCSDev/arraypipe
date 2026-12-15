"""Unit tests for the backend-agnostic arraypipe.model_training engine."""

from __future__ import annotations

from dataclasses import dataclass

from arraypipe.model_training import (
    LivePassClock,
    HeldOutMetric,
    HeldOutSample,
    NamedHeldOutMetric,
    PassClock,
    PlateauTracker,
    PrimaryMetric,
    PostStepHookCallback,
    RetryStepControl,
    StepHistory,
    StepRecord,
    TelemetryEmitCallback,
    TrainingLoop,
    TrainingLoopState,
    restore_keyboard_interrupt,
)


@dataclass(frozen=True)
class _LossRecord(StepRecord):
    step: int
    loss: float


def test_training_loop_retry_telemetry_and_stop() -> None:
    emitted: list[dict[str, object]] = []
    seen_steps: list[int] = []
    retried_once = False

    def execute_attempt(state: TrainingLoopState) -> None:
        nonlocal retried_once
        if state.step == 2 and not retried_once:
            retried_once = True
            raise RetryStepControl()
        state.record = {"step": state.step}

    loop = TrainingLoop(
        callbacks=(
            TelemetryEmitCallback(emit=emitted.append),
            PostStepHookCallback(
                after=seen_steps.append,
                stop_requested=lambda: len(seen_steps) >= 3,
            ),
        ),
    )
    records = loop.run(range(1, 6), execute_attempt=execute_attempt)
    assert [r["step"] for r in records] == [1, 2, 3]
    assert [r["attempt"] for r in records] == [0, 1, 0]
    assert emitted == records
    assert seen_steps == [1, 2, 3]


def test_step_history_and_pass_clock() -> None:
    history: StepHistory[_LossRecord] = StepHistory.empty()
    history = history.appended(_LossRecord(step=1, loss=1.5))
    history = history.appended(_LossRecord(step=2, loss=0.8))
    assert history.at(1).record_at(0).loss == 1.5
    assert history.last().record_at(0).loss == 0.8

    sw = LivePassClock().start()
    assert sw.elapsed_ms() >= 0.0
    assert callable(restore_keyboard_interrupt)



def test_pass_clock_synchronize_hook() -> None:
    sync_calls = 0

    def _count_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1

    PassClock.set_synchronize(_count_sync)
    try:
        sw_sync = PassClock.stopwatch()
        _ = sw_sync.elapsed_ms()
        assert sync_calls >= 2
    finally:
        PassClock.set_synchronize(lambda: None)



class AuxValMetric(NamedHeldOutMetric):
    pass


def test_plateau_tracker_and_named_metrics() -> None:
    assert PrimaryMetric().label == "primary"
    assert AuxValMetric().label == "aux_val"
    assert HeldOutMetric.from_wire("primary") == PrimaryMetric()
    from arraypipe.model_training.plateau_tracker import MeasuredStart
    tracker = PlateauTracker(min_steps=10, start=MeasuredStart(HeldOutSample(values=(1.0, 1.1, 0.9, 1.0)), step=0))
    reading = tracker.observe(HeldOutSample(values=(0.5, 0.55, 0.45, 0.5)), step=10)
    assert reading.improved is True and reading.promotes_best is True and reading.steps_since_best == 0


if __name__ == "__main__":
    test_training_loop_retry_telemetry_and_stop()
    test_step_history_and_pass_clock()
    test_pass_clock_synchronize_hook()
    test_plateau_tracker_and_named_metrics()
    print("ALL MODEL TRAINING ENGINE TESTS PASSED")
