"""
DRISHTI Engine — Deterministic Rule Evaluation.
Evaluates synchronized visual posture and acoustic cadence frames into observable
pedagogical activity categories.

ETHICAL CHARTER & DESIGN CONSTRAINTS:
- Categorizes observable, physical room-level instructional configurations.
- NEVER claims or attempts to detect student emotion, attentiveness, engagement,
  fatigue, or cognitive state from posture or audio telemetry.
- Transparent, fixed boolean thresholds with zero black-box probability guesses.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

from drishti.core.types import AcousticFrame, PoseFrame


class ActivityCategory(str, Enum):
    """Observable classroom operational activity categories."""
    QUIET_LECTURE = "QUIET_LECTURE"
    GROUP_DISCUSSION = "GROUP_DISCUSSION"
    INDIVIDUAL_WORK = "INDIVIDUAL_WORK"
    TEACHER_LED_EXPLANATION = "TEACHER_LED_EXPLANATION"
    TRANSITION = "TRANSITION"
    UNCERTAIN = "UNCERTAIN"


# Documented physical threshold constants
# 1. Whole-room kinetic motion threshold indicating transitions (standing, shifting)
MOTION_TRANSITION_THRESHOLD: float = 0.50

# 2. Individual desk work posture (deep downward head pitch) and quiet sound floor
PITCH_INDIVIDUAL_WORK_MAX_DEG: float = -14.0
RMS_INDIVIDUAL_WORK_MAX_DB: float = -45.0
BURSTS_INDIVIDUAL_WORK_MAX: float = 1.0

# 3. Collaborative group discussion (multi-speaker vocal energy and bodily movement)
RMS_GROUP_DISCUSSION_MIN_DB: float = -26.0
BURSTS_GROUP_DISCUSSION_MIN: float = 3.0
SILENCE_GROUP_DISCUSSION_MAX: float = 0.35
MOTION_GROUP_DISCUSSION_MIN: float = 0.20

# 4. Teacher-led explanation (heads aligned towards front, steady single-speaker cadence)
PITCH_TEACHER_MIN_DEG: float = -6.0
PITCH_TEACHER_MAX_DEG: float = 10.0
RMS_TEACHER_MIN_DB: float = -35.0
BURSTS_TEACHER_MIN: float = 1.5
SILENCE_TEACHER_MAX: float = 0.60
MOTION_TEACHER_MAX: float = 0.30

# 5. Quiet lecture (heads neutral/slightly down, passive quiet room)
PITCH_QUIET_LECTURE_MIN_DEG: float = -14.0
PITCH_QUIET_LECTURE_MAX_DEG: float = 2.0
RMS_QUIET_LECTURE_MAX_DB: float = -32.0
BURSTS_QUIET_LECTURE_MAX: float = 2.0
MOTION_QUIET_LECTURE_MAX: float = 0.20


def evaluate_classroom_activity(pose: PoseFrame, acoustic: AcousticFrame) -> ActivityCategory:
    """
    Deterministically evaluates observable classroom activity from synchronized
    PoseFrame and AcousticFrame.

    Parameters:
        pose (PoseFrame): Visual kinematics and posture frame.
        acoustic (AcousticFrame): Acoustic cadence and energy frame.

    Returns:
        ActivityCategory: One of QUIET_LECTURE, GROUP_DISCUSSION, INDIVIDUAL_WORK,
                          TEACHER_LED_EXPLANATION, TRANSITION, or UNCERTAIN.

    Raises:
        TypeError: If pose or acoustic are not of valid type.
        ValueError: If numeric fields contain NaN or infinite values.
    """
    if not isinstance(pose, PoseFrame):
        raise TypeError(f"Expected pose to be PoseFrame, got {type(pose).__name__}")
    if not isinstance(acoustic, AcousticFrame):
        raise TypeError(f"Expected acoustic to be AcousticFrame, got {type(acoustic).__name__}")

    # Check for NaN / Inf
    for val, name in [
        (pose.mean_pitch_deg, "pose.mean_pitch_deg"),
        (pose.mean_yaw_deg, "pose.mean_yaw_deg"),
        (pose.collective_motion_density, "pose.collective_motion_density"),
        (acoustic.rms_energy_db, "acoustic.rms_energy_db"),
        (acoustic.silence_fraction, "acoustic.silence_fraction"),
        (acoustic.speech_cadence_bursts, "acoustic.speech_cadence_bursts"),
    ]:
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Invalid non-finite value in {name}: {val}")

    # Rule 1: High collective motion density -> TRANSITION
    if pose.collective_motion_density >= MOTION_TRANSITION_THRESHOLD:
        return ActivityCategory.TRANSITION

    # Rule 2: Multi-source conversation & active dialogue turns -> GROUP_DISCUSSION
    is_group_acoustic = (
        acoustic.turn_taking_active or
        (acoustic.rms_energy_db >= RMS_GROUP_DISCUSSION_MIN_DB and
         acoustic.speech_cadence_bursts >= BURSTS_GROUP_DISCUSSION_MIN)
    )
    if (is_group_acoustic and
        acoustic.silence_fraction < SILENCE_GROUP_DISCUSSION_MAX and
        pose.collective_motion_density >= MOTION_GROUP_DISCUSSION_MIN):
        return ActivityCategory.GROUP_DISCUSSION

    # Rule 3: Deep downward head pitch with low sound floor -> INDIVIDUAL_WORK
    if (pose.mean_pitch_deg <= PITCH_INDIVIDUAL_WORK_MAX_DEG and
        acoustic.rms_energy_db <= RMS_INDIVIDUAL_WORK_MAX_DB and
        acoustic.speech_cadence_bursts <= BURSTS_INDIVIDUAL_WORK_MAX and
        not acoustic.turn_taking_active and
        pose.collective_motion_density < 0.20):
        return ActivityCategory.INDIVIDUAL_WORK

    # Rule 4: Forward/upward head orientation with steady single-speaker cadence -> TEACHER_LED_EXPLANATION
    if (PITCH_TEACHER_MIN_DEG <= pose.mean_pitch_deg <= PITCH_TEACHER_MAX_DEG and
        acoustic.rms_energy_db >= RMS_TEACHER_MIN_DB and
        acoustic.speech_cadence_bursts >= BURSTS_TEACHER_MIN and
        acoustic.silence_fraction <= SILENCE_TEACHER_MAX and
        not acoustic.turn_taking_active and
        pose.collective_motion_density < MOTION_TEACHER_MAX):
        return ActivityCategory.TEACHER_LED_EXPLANATION

    # Rule 5: Neutral forward posture with low room sound floor -> QUIET_LECTURE
    if (PITCH_QUIET_LECTURE_MIN_DEG < pose.mean_pitch_deg <= PITCH_QUIET_LECTURE_MAX_DEG and
        acoustic.rms_energy_db <= RMS_QUIET_LECTURE_MAX_DB and
        acoustic.speech_cadence_bursts < BURSTS_QUIET_LECTURE_MAX and
        not acoustic.turn_taking_active and
        pose.collective_motion_density < MOTION_QUIET_LECTURE_MAX):
        return ActivityCategory.QUIET_LECTURE

    # Unmatched or contradictory telemetry signals -> UNCERTAIN
    return ActivityCategory.UNCERTAIN
