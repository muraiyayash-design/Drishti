"""
DRISHTI Rules Engine Tests — Milestone 2.2.
Tests deterministic activity classification for all 6 categories and invalid inputs.
"""

import pytest
import math
from drishti.core.types import AcousticFrame, PoseFrame
from drishti.engine.rules import (
    ActivityCategory,
    evaluate_classroom_activity,
)


def make_pose(
    mean_pitch_deg: float = 0.0,
    mean_yaw_deg: float = 0.0,
    mean_roll_deg: float = 0.0,
    collective_motion_density: float = 0.05,
    active_occupant_count: int = 24,
) -> PoseFrame:
    """Helper to construct a valid PoseFrame."""
    return PoseFrame(
        timestamp_seconds=1.0,
        frame_index=30,
        mean_pitch_deg=mean_pitch_deg,
        mean_yaw_deg=mean_yaw_deg,
        mean_roll_deg=mean_roll_deg,
        collective_motion_density=collective_motion_density,
        active_occupant_count=active_occupant_count,
    )


def make_acoustic(
    rms_energy_db: float = -40.0,
    spectral_flux: float = 0.2,
    dominant_frequency_hz: float = 300.0,
    silence_fraction: float = 0.5,
    speech_cadence_bursts: float = 1.0,
    turn_taking_active: bool = False,
) -> AcousticFrame:
    """Helper to construct a valid AcousticFrame."""
    return AcousticFrame(
        timestamp_seconds=1.0,
        frame_index=10,
        rms_energy_db=rms_energy_db,
        spectral_flux=spectral_flux,
        dominant_frequency_hz=dominant_frequency_hz,
        silence_fraction=silence_fraction,
        speech_cadence_bursts=speech_cadence_bursts,
        turn_taking_active=turn_taking_active,
    )


class TestClassroomActivityRuleEngine:
    """Verify each observable classroom activity category and edge cases."""

    def test_transition_high_motion(self) -> None:
        """High collective motion density must map to TRANSITION regardless of acoustics."""
        pose = make_pose(collective_motion_density=0.65, mean_pitch_deg=-10.0)
        acoustic = make_acoustic(rms_energy_db=-25.0)
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.TRANSITION

    def test_transition_exact_threshold(self) -> None:
        """Motion density exactly at threshold (0.50) triggers TRANSITION."""
        pose = make_pose(collective_motion_density=0.50)
        acoustic = make_acoustic(rms_energy_db=-50.0)
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.TRANSITION

    def test_group_discussion(self) -> None:
        """Active turn-taking with elevated motion and vocal sound maps to GROUP_DISCUSSION."""
        pose = make_pose(collective_motion_density=0.35, mean_pitch_deg=-8.0)
        acoustic = make_acoustic(
            rms_energy_db=-22.0,
            silence_fraction=0.20,
            speech_cadence_bursts=4.5,
            turn_taking_active=True,
        )
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.GROUP_DISCUSSION

    def test_individual_work(self) -> None:
        """Deep downward head pitch and quiet sound floor maps to INDIVIDUAL_WORK."""
        pose = make_pose(mean_pitch_deg=-22.0, collective_motion_density=0.04)
        acoustic = make_acoustic(
            rms_energy_db=-52.0,
            speech_cadence_bursts=0.1,
            silence_fraction=0.90,
            turn_taking_active=False,
        )
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.INDIVIDUAL_WORK

    def test_teacher_led_explanation(self) -> None:
        """Forward head orientation and steady single-speaker cadence maps to TEACHER_LED_EXPLANATION."""
        pose = make_pose(mean_pitch_deg=-1.0, collective_motion_density=0.12)
        acoustic = make_acoustic(
            rms_energy_db=-28.0,
            speech_cadence_bursts=2.5,
            silence_fraction=0.40,
            turn_taking_active=False,
        )
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.TEACHER_LED_EXPLANATION

    def test_quiet_lecture(self) -> None:
        """Slightly downward neutral posture with passive quiet acoustics maps to QUIET_LECTURE."""
        pose = make_pose(mean_pitch_deg=-4.0, collective_motion_density=0.08)
        acoustic = make_acoustic(
            rms_energy_db=-38.0,
            speech_cadence_bursts=1.2,
            silence_fraction=0.70,
            turn_taking_active=False,
        )
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.QUIET_LECTURE

    def test_uncertain_contradictory_signals(self) -> None:
        """Contradictory or unclassifiable signals must return UNCERTAIN."""
        # Extreme upward pitch (looking at ceiling) + loud single acoustic blast
        pose = make_pose(mean_pitch_deg=45.0, collective_motion_density=0.10)
        acoustic = make_acoustic(rms_energy_db=-70.0, speech_cadence_bursts=0.0)
        result = evaluate_classroom_activity(pose, acoustic)
        assert result == ActivityCategory.UNCERTAIN

    def test_invalid_type_pose(self) -> None:
        """Passing non-PoseFrame object must raise TypeError."""
        acoustic = make_acoustic()
        with pytest.raises(TypeError, match="Expected pose to be PoseFrame"):
            evaluate_classroom_activity("invalid_pose", acoustic)  # type: ignore

    def test_invalid_type_acoustic(self) -> None:
        """Passing non-AcousticFrame object must raise TypeError."""
        pose = make_pose()
        with pytest.raises(TypeError, match="Expected acoustic to be AcousticFrame"):
            evaluate_classroom_activity(pose, 12345)  # type: ignore

    def test_none_inputs_raise_type_error(self) -> None:
        """Passing None must raise TypeError."""
        with pytest.raises(TypeError):
            evaluate_classroom_activity(None, make_acoustic())  # type: ignore
        with pytest.raises(TypeError):
            evaluate_classroom_activity(make_pose(), None)  # type: ignore

    def test_non_finite_values_raise_value_error(self) -> None:
        """Passing NaN or Inf inside frames must raise ValueError."""
        # Using object.__setattr__ to bypass frozen dataclass to simulate corrupt memory
        pose = make_pose()
        object.__setattr__(pose, "mean_pitch_deg", float("nan"))
        acoustic = make_acoustic()
        with pytest.raises(ValueError, match="Invalid non-finite value"):
            evaluate_classroom_activity(pose, acoustic)
