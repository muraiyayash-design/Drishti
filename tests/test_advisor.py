"""Tests for DRISHTI sustained attendance, session dynamics, and teaching suggestions."""

import pytest

from drishti.analytics import (
    SustainedAttendanceTracker,
    analyze_session_dynamics,
    compute_engagement_index,
    generate_teaching_suggestions,
)
from drishti.core.types import AcousticFrame, DataSource, PoseFrame, SubjectPoseVector
from drishti.engine.rules import ActivityCategory
from drishti.pipeline.pipeline import PipelineStepResult
from drishti.storage.ledger import ClassificationRecord


def _make_step(
    ts: float,
    idx: int,
    category: ActivityCategory,
    occupants: int = 2,
    motion: float = 0.2,
    pitch: float = 0.0,
    yaw: float = 0.0,
    rms_db: float = -30.0,
    bursts: float = 2.0,
    turn_taking: bool = True,
) -> PipelineStepResult:
    slots = [
        SubjectPoseVector(
            slot_id=f"slot_{i + 1:02d}",
            head_pitch_deg=pitch,
            head_yaw_deg=yaw,
            head_roll_deg=0.0,
            torso_upright_ratio=0.95,
            movement_intensity=motion,
        )
        for i in range(occupants)
    ]
    pose = PoseFrame(
        timestamp_seconds=ts,
        frame_index=idx,
        mean_pitch_deg=pitch,
        mean_yaw_deg=yaw,
        mean_roll_deg=0.0,
        collective_motion_density=motion,
        active_occupant_count=occupants,
        subject_vectors=tuple(slots),
        data_source=DataSource.HARDWARE_SENSOR,
    )
    acoustic = AcousticFrame(
        timestamp_seconds=ts,
        frame_index=idx,
        rms_energy_db=rms_db,
        spectral_flux=0.2,
        dominant_frequency_hz=300.0,
        silence_fraction=0.3,
        speech_cadence_bursts=bursts,
        turn_taking_active=turn_taking,
        data_source=DataSource.HARDWARE_SENSOR,
    )
    record = ClassificationRecord(
        id=idx + 1,
        session_id="test_sess",
        timestamp_seconds=ts,
        activity_category=category,
        data_source=DataSource.HARDWARE_SENSOR,
    )
    return PipelineStepResult(
        session_id="test_sess",
        timestamp_seconds=ts,
        frame_index=idx,
        activity_category=category,
        pose_frame=pose,
        acoustic_frame=acoustic,
        record=record,
    )


def test_sustained_attendance_filters_transient() -> None:
    steps = [
        _make_step(0.0, 0, ActivityCategory.QUIET_LECTURE, occupants=2),
        _make_step(1.0, 1, ActivityCategory.QUIET_LECTURE, occupants=2),
        _make_step(2.0, 2, ActivityCategory.QUIET_LECTURE, occupants=3),  # transient 3rd slot
        _make_step(3.0, 3, ActivityCategory.QUIET_LECTURE, occupants=2),
    ]
    summary = SustainedAttendanceTracker(min_presence_ratio=0.5, min_frames=2).evaluate(steps)
    assert summary.peak_occupant_count == 3
    assert summary.confirmed_present_count == 2
    statuses = {r.slot_id: r.status for r in summary.records}
    assert statuses["slot_01"] == "PRESENT"
    assert statuses["slot_02"] == "PRESENT"
    assert statuses["slot_03"] == "TRANSIENT"


def test_engagement_index_bounds_and_dynamics() -> None:
    quiet = _make_step(0.0, 0, ActivityCategory.QUIET_LECTURE, motion=0.01, pitch=-30.0, yaw=30.0, rms_db=-55.0, bursts=0.0, turn_taking=False)
    active = _make_step(1.0, 1, ActivityCategory.GROUP_DISCUSSION, motion=0.35, pitch=0.0, yaw=0.0, rms_db=-18.0, bursts=4.0, turn_taking=True)

    low_score = compute_engagement_index(quiet.pose_frame, quiet.acoustic_frame)
    high_score = compute_engagement_index(active.pose_frame, active.acoustic_frame)
    assert 0.0 <= low_score < high_score <= 100.0

    dynamics = analyze_session_dynamics([quiet, active])
    assert dynamics.min_engagement_index == low_score
    assert dynamics.peak_engagement_index == high_score
    assert 0.0 <= dynamics.inactivity_ratio <= 1.0


def test_teaching_suggestions_for_passive_lecture() -> None:
    steps = [
        _make_step(float(i), i, ActivityCategory.QUIET_LECTURE, motion=0.01, rms_db=-52.0, bursts=0.0, turn_taking=False)
        for i in range(5)
    ]
    att = SustainedAttendanceTracker().evaluate(steps)
    dyn = analyze_session_dynamics(steps)
    suggestions = generate_teaching_suggestions(dyn, att)
    assert len(suggestions) >= 1
    assert any(s.priority == "HIGH" for s in suggestions)


def test_invalid_tracker_args() -> None:
    with pytest.raises(ValueError):
        SustainedAttendanceTracker(min_presence_ratio=0.0)
    with pytest.raises(ValueError):
        SustainedAttendanceTracker(min_frames=0)
