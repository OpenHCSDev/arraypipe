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



def test_phase5e_calibration_timer_jsonl_and_canonical_json() -> None:
    import tempfile
    from pathlib import Path
    from arraypipe.model_training import (
        StartupPhaseTimer,
        canonical_json,
        expected_calibration_error,
        read_jsonl_rows,
        value_digest,
    )

    assert expected_calibration_error([0.0, 1.0], [0.0, 1.0]) == 0.0
    assert abs(expected_calibration_error([0.8, 0.8], [0.0, 0.0]) - 0.8) < 1e-12
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert len(value_digest({"a": 2, "b": 1})) == 64

    timer = StartupPhaseTimer(label="test")
    elapsed = timer.mark("init")
    assert elapsed >= 0.0 and "init" in timer.phases

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "rows.jsonl"
        p.write_text('{"x": 1}\n{"x": 2}\n', encoding="utf-8")
        rows = read_jsonl_rows(p)
        assert rows == [{"x": 1}, {"x": 2}]



def test_phase5f_lr_schedules_and_state() -> None:
    from arraypipe.model_training import (
        ConstantLrSchedule,
        CosineLrSchedule,
        LrScheduleState,
        WarmupPeakLrSchedule,
        adam_warmup_fraction,
        adam_warmup_steps,
    )

    assert adam_warmup_steps(200) == 45
    assert abs(adam_warmup_fraction(200) - 45 / 200) < 1e-12
    assert ConstantLrSchedule(0.5).factor(10) == 0.5

    wp = WarmupPeakLrSchedule(steps=100, warmup=0.1)
    assert wp.ramp == 10
    assert abs(wp.factor(0) - 0.1) < 1e-12
    assert wp.factor(10) == 1.0

    cos = CosineLrSchedule(steps=100, warmup=0.1, floor=0.1)
    assert abs(cos.factor(10) - 1.0) < 1e-12
    assert abs(cos.factor(100) - 0.1) < 1e-12

    state = LrScheduleState.fresh()
    assert state.multiplier(0.5) == 1.0
    assert abs(LrScheduleState(decays_used=2, adaptive_scale=0.8).multiplier(0.5) - 0.2) < 1e-12





def test_unified_calibrated_pass_clock_roofline_and_held_backend_delegation() -> None:
    import pytest
    from arraypipe.model_training.pass_clock import (
        CpuPassClock,
        HeldPassClock,
        PassClock,
        PassInterval,
        PassIntervalEnd,
    )

    clock = CpuPassClock()
    # 1. Fail loud on uncalibrated estimate without live capture and on invalid hardware intervals
    with pytest.raises(RuntimeError):
        clock.estimate_pass_ms(pass_units=1.0)
    with pytest.raises(ValueError):
        PassIntervalEnd(-0.5)
    with pytest.raises(ValueError):
        PassIntervalEnd(float("nan"))

    # 2. Unclean (JIT-compiling) or sub-pass intervals never poison _ema_ms_per_pass
    jit_val = clock.record_and_measure(PassIntervalEnd(60_000.0, clean=False), pass_units=1.0, tokens=64)
    assert jit_val == 60_000.0
    assert not clock.is_calibrated()
    sub_val = clock.record_and_measure(PassIntervalEnd(8.0, clean=True), pass_units=2.0 / 12.0, tokens=512)
    assert not clock.is_calibrated()
    assert sub_val > 0.0

    # 3. Roofline token normalization: B=27, T=256 (6912 tokens) @ 135.0 ms -> 1.25 ms/canonical-64tok-pass,
    #    matching B=128, T=64 (8192 tokens) @ 160.0 ms -> 1.25 ms/canonical-64tok-pass!
    is_inf = [False]
    PassClock.set_inference_predicate(lambda: is_inf[0])
    try:
        # Autograd forward (1.6x slower: 2.00 ms canonical) calibrates False slot first
        est_grad = clock.record_and_measure(PassIntervalEnd(216.0, clean=True), pass_units=1.0, tokens=6912)
        assert abs(est_grad - 2.0) < 1e-3
        # Once clean inference (no_grad) calibrates (1.25 ms canonical), BOTH inference and autograd read 1.25 ms
        is_inf[0] = True
        est_inf_a = clock.record_and_measure(PassIntervalEnd(135.0, clean=True), pass_units=1.0, tokens=6912)
        est_inf_b = clock.record_and_measure(PassIntervalEnd(160.0, clean=True), pass_units=1.0, tokens=8192)
        assert abs(est_inf_a - 1.25) < 1e-3
        assert abs(est_inf_b - 1.25) < 1e-3
        is_inf[0] = False
        assert abs(clock.estimate_pass_ms(pass_units=1.0) - 1.25) < 1e-3
        assert abs(clock.estimate_pass_ms(pass_units=3.5) - 4.375) < 1e-3
    finally:
        PassClock.set_inference_predicate(lambda: True)

    # 4. HeldPassClock delegates to the active custom backend clock and replays identically
    class _FixedBackendClock(PassClock):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def _open_interval(self) -> PassInterval:
            self.calls += 1
            clock_calls = self.calls

            class _FixedInterval(PassInterval):
                def __init__(self) -> None:
                    self._excluded_ns = 0

                def capture_end(self) -> PassIntervalEnd:
                    return PassIntervalEnd(4.0 + float(clock_calls), clean=True)

            return _FixedInterval()

    backend = _FixedBackendClock()
    prev = PassClock.active_clock()
    PassClock.install(backend)
    try:
        held = HeldPassClock()
        with held.active():
            r1 = PassClock.stopwatch().row_elapsed_ms(
                executed_steps=12, num_layers=12, row_tokens=64, batch_rows=1, calibrate_tokens=64
            )
            r2 = PassClock.stopwatch().row_elapsed_ms(
                executed_steps=24, num_layers=12, row_tokens=64, batch_rows=1, calibrate_tokens=0
            )
        assert backend.calls == 2
        with held.active():
            replay1 = PassClock.stopwatch().row_elapsed_ms(
                executed_steps=12, num_layers=12, row_tokens=64, batch_rows=1, calibrate_tokens=64
            )
            replay2 = PassClock.stopwatch().row_elapsed_ms(
                executed_steps=24, num_layers=12, row_tokens=64, batch_rows=1, calibrate_tokens=0
            )
        assert (replay1, replay2) == (r1, r2)
    finally:
        PassClock.install(prev)


if __name__ == "__main__":
    test_training_loop_retry_telemetry_and_stop()
    test_step_history_and_pass_clock()
    test_pass_clock_synchronize_hook()
    test_plateau_tracker_and_named_metrics()
    test_phase5e_calibration_timer_jsonl_and_canonical_json()
    test_phase5f_lr_schedules_and_state()
    print("ALL MODEL TRAINING ENGINE TESTS PASSED")


def test_forgetting_curve_and_brier_prior_and_foreign_types() -> None:
    import math
    from arraypipe.model_training.forgetting_curve import (
        DECAY,
        DEFAULT_ADAMW_BETA1,
        DEFAULT_ADAMW_BETA2,
        FACTOR,
        STABLE_RECALL,
    )
    from arraypipe.model_training.brier_prior import (
        CHANCE_BRIER_ERROR,
        CalibratedEpistemicPrior,
        CalibrationInputs,
        EVEN_ODDS,
    )
    from arraypipe.model_training.foreign_types import (
        finite_float,
        finite_float_from,
        is_dict,
        is_list,
        parse_finite_float,
    )
    from arraypipe.model_training.http_json import (
        http_request_bytes,
        http_json_value,
    )
    from arraypipe.model_training.lr_schedule import (
        DEFAULT_ADAMW_BETA1 as LR_BETA1,
        DEFAULT_ADAMW_BETA2 as LR_BETA2,
    )

    assert math.isclose(STABLE_RECALL, 0.9, rel_tol=1e-12)
    assert math.isclose((1.0 + FACTOR) ** DECAY, STABLE_RECALL, rel_tol=1e-12)
    assert DEFAULT_ADAMW_BETA1 == LR_BETA1
    assert DEFAULT_ADAMW_BETA2 == LR_BETA2
    assert CHANCE_BRIER_ERROR == 0.25
    assert EVEN_ODDS == 0.5
    prior = CalibratedEpistemicPrior()
    assert prior.derived_boundary_weights() == (0.5, 1.0)
    assert CalibrationInputs().derived_boundary_weights() == (0.5, 1.0)
    assert is_dict({"a": 1}) and not is_dict([1])
    assert is_list([1]) and not is_list({"a": 1})
    assert finite_float(3.5) == 3.5
    assert finite_float(float("nan")) is None
    assert finite_float(True) is None
    assert parse_finite_float("2.25") == 2.25
    assert finite_float_from({"x": 1.5}, "x") == 1.5
    assert callable(http_request_bytes) and callable(http_json_value)
    test_unified_calibrated_pass_clock_roofline_and_held_backend_delegation()
