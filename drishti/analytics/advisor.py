"""
DRISHTI Analytics — Sustained Attendance, Session Dynamics & Teaching Advisor.

Implements:
1. Sustained-Presence Attendance Tracking (anonymous slot-based, zero biometrics).
2. Multimodal Engagement & Session Dynamics Analysis (head pose, motion, acoustics).
3. Offline Context-Aware Teaching Suggestion Engine (assistive decision support).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from drishti.core.types import AcousticFrame, PoseFrame
from drishti.engine.rules import ActivityCategory
from drishti.pipeline.pipeline import PipelineStepResult


@dataclass(frozen=True)
class AttendanceRecord:
    """Timestamped sustained-presence record for an anonymous participant slot."""
    slot_id: str
    first_seen_sec: float
    last_seen_sec: float
    frames_detected: int
    presence_ratio: float
    status: str  # "PRESENT" or "TRANSIENT"


@dataclass(frozen=True)
class AttendanceSummary:
    """Session-level sustained attendance summary."""
    total_steps: int
    confirmed_present_count: int
    peak_occupant_count: int
    records: List[AttendanceRecord]


@dataclass(frozen=True)
class SessionDynamicsSummary:
    """Aggregated engagement and pacing metrics across the session."""
    mean_engagement_index: float
    peak_engagement_index: float
    min_engagement_index: float
    inactivity_ratio: float
    attention_drop_timestamps: List[float]
    interaction_peak_timestamps: List[float]
    activity_distribution_pct: Dict[str, float]


@dataclass(frozen=True)
class TeachingSuggestion:
    """Context-aware assistive teaching recommendation."""
    priority: str  # "HIGH", "MEDIUM", "INFO"
    category: str
    observation: str
    suggestion: str


class SustainedAttendanceTracker:
    """
    Tracks sustained presence of anonymous participant slots across frames
    to eliminate false positives from brief/temporary appearances.
    """

    def __init__(self, min_presence_ratio: float = 0.35, min_frames: int = 2) -> None:
        if not 0.0 < min_presence_ratio <= 1.0:
            raise ValueError("min_presence_ratio must be in (0.0, 1.0]")
        if min_frames < 1:
            raise ValueError("min_frames must be >= 1")
        self.min_presence_ratio = min_presence_ratio
        self.min_frames = min_frames

    def evaluate(self, results: Sequence[PipelineStepResult]) -> AttendanceSummary:
        """Computes sustained-presence attendance logs from pipeline step results."""
        total_steps = len(results)
        if total_steps == 0:
            return AttendanceSummary(
                total_steps=0,
                confirmed_present_count=0,
                peak_occupant_count=0,
                records=[],
            )

        slot_stats: Dict[str, Dict[str, float]] = {}
        peak_count = 0

        for step in results:
            ts = step.timestamp_seconds
            pose = step.pose_frame
            count = pose.active_occupant_count
            if count > peak_count:
                peak_count = count

            # Use explicit subject vectors when available; otherwise synthesize anonymous slot IDs from count
            if pose.subject_vectors:
                active_slots = [sv.slot_id for sv in pose.subject_vectors]
            else:
                active_slots = [f"slot_{i + 1:02d}" for i in range(count)]

            for slot_id in active_slots:
                if slot_id not in slot_stats:
                    slot_stats[slot_id] = {
                        "first_seen": ts,
                        "last_seen": ts,
                        "frames": 1,
                    }
                else:
                    slot_stats[slot_id]["last_seen"] = ts
                    slot_stats[slot_id]["frames"] += 1

        records: List[AttendanceRecord] = []
        confirmed = 0

        for slot_id in sorted(slot_stats.keys()):
            st_data = slot_stats[slot_id]
            frames_detected = int(st_data["frames"])
            ratio = frames_detected / total_steps
            is_present = (frames_detected >= self.min_frames) and (ratio >= self.min_presence_ratio)
            status = "PRESENT" if is_present else "TRANSIENT"
            if is_present:
                confirmed += 1

            records.append(
                AttendanceRecord(
                    slot_id=slot_id,
                    first_seen_sec=round(float(st_data["first_seen"]), 2),
                    last_seen_sec=round(float(st_data["last_seen"]), 2),
                    frames_detected=frames_detected,
                    presence_ratio=round(ratio, 3),
                    status=status,
                )
            )

        return AttendanceSummary(
            total_steps=total_steps,
            confirmed_present_count=confirmed,
            peak_occupant_count=peak_count,
            records=records,
        )


def compute_engagement_index(pose: PoseFrame, acoustic: AcousticFrame) -> float:
    """
    Fuses multimodal visual and acoustic signals into a bounded [0.0, 100.0]
    interaction & engagement index for session dynamics analysis.
    """
    # 1. Head orientation alignment score (0..35): upright/forward focus scores higher
    yaw_penalty = min(abs(pose.mean_yaw_deg) / 45.0, 1.0)
    pitch_penalty = min(max(0.0, -pose.mean_pitch_deg - 10.0) / 35.0, 1.0)
    orientation_score = 35.0 * (1.0 - 0.5 * yaw_penalty - 0.5 * pitch_penalty)

    # 2. Movement / physical activity score (0..25): moderate movement indicates active participation
    motion = min(max(pose.collective_motion_density, 0.0), 1.0)
    motion_score = 25.0 * min(motion / 0.35, 1.0)

    # 3. Acoustic participation score (0..40): vocal energy + turn-taking + burst rate
    db_norm = min(max((acoustic.rms_energy_db + 60.0) / 45.0, 0.0), 1.0)
    burst_norm = min(max(acoustic.speech_cadence_bursts / 4.0, 0.0), 1.0)
    turn_bonus = 10.0 if acoustic.turn_taking_active else 0.0
    acoustic_score = (20.0 * db_norm) + (10.0 * burst_norm) + turn_bonus

    total = orientation_score + motion_score + acoustic_score
    return round(min(max(total, 0.0), 100.0), 1)


def analyze_session_dynamics(results: Sequence[PipelineStepResult]) -> SessionDynamicsSummary:
    """Analyzes engagement trends, inactivity, attention drops, and interaction peaks."""
    if not results:
        return SessionDynamicsSummary(
            mean_engagement_index=0.0,
            peak_engagement_index=0.0,
            min_engagement_index=0.0,
            inactivity_ratio=0.0,
            attention_drop_timestamps=[],
            interaction_peak_timestamps=[],
            activity_distribution_pct={},
        )

    scores: List[float] = []
    inactive_steps = 0
    drops: List[float] = []
    peaks: List[float] = []
    cat_counts: Dict[str, int] = {}

    for step in results:
        idx_score = compute_engagement_index(step.pose_frame, step.acoustic_frame)
        scores.append(idx_score)

        # Inactivity: very low motion and quiet sound floor
        if step.pose_frame.collective_motion_density < 0.03 and step.acoustic_frame.rms_energy_db < -45.0:
            inactive_steps += 1

        if idx_score < 30.0:
            drops.append(round(step.timestamp_seconds, 2))
        elif idx_score >= 65.0:
            peaks.append(round(step.timestamp_seconds, 2))

        cat = step.activity_category.value
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    total = len(results)
    dist_pct = {k: round((v / total) * 100.0, 1) for k, v in cat_counts.items()}

    return SessionDynamicsSummary(
        mean_engagement_index=round(sum(scores) / total, 1),
        peak_engagement_index=round(max(scores), 1),
        min_engagement_index=round(min(scores), 1),
        inactivity_ratio=round(inactive_steps / total, 3),
        attention_drop_timestamps=drops,
        interaction_peak_timestamps=peaks,
        activity_distribution_pct=dist_pct,
    )


def generate_teaching_suggestions(
    dynamics: SessionDynamicsSummary,
    attendance: AttendanceSummary,
) -> List[TeachingSuggestion]:
    """
    Generates offline, context-aware assistive teaching suggestions based on
    session dynamics, activity distribution, and sustained attendance.
    """
    suggestions: List[TeachingSuggestion] = []
    dist = dynamics.activity_distribution_pct

    quiet_pct = dist.get(ActivityCategory.QUIET_LECTURE.value, 0.0)
    group_pct = dist.get(ActivityCategory.GROUP_DISCUSSION.value, 0.0)
    transition_pct = dist.get(ActivityCategory.TRANSITION.value, 0.0)

    if quiet_pct >= 60.0:
        suggestions.append(
            TeachingSuggestion(
                priority="HIGH",
                category="Pacing & Interaction",
                observation=f"Passive lecture/quiet mode accounted for {quiet_pct}% of the session.",
                suggestion="Introduce a 3–5 minute think-pair-share or concept check question to re-energize participation.",
            )
        )

    if dynamics.inactivity_ratio >= 0.55 or dynamics.mean_engagement_index < 35.0:
        suggestions.append(
            TeachingSuggestion(
                priority="HIGH",
                category="Attention & Energy",
                observation=f"Mean engagement index was {dynamics.mean_engagement_index}/100 with {round(dynamics.inactivity_ratio * 100, 1)}% low-activity intervals.",
                suggestion="Break up sustained stillness with a quick poll, cold-call prompt, or whiteboard demonstration.",
            )
        )

    if transition_pct >= 25.0:
        suggestions.append(
            TeachingSuggestion(
                priority="MEDIUM",
                category="Classroom Management",
                observation=f"Transitions consumed {transition_pct}% of observed time.",
                suggestion="Pre-stage materials or group assignments before switching activities to reduce transition overhead.",
            )
        )

    if group_pct >= 25.0 and dynamics.mean_engagement_index >= 55.0:
        suggestions.append(
            TeachingSuggestion(
                priority="INFO",
                category="Collaborative Momentum",
                observation=f"Strong collaborative discussion ({group_pct}%) and healthy interaction index ({dynamics.mean_engagement_index}/100).",
                suggestion="Maintain this balance; consider a brief plenary synthesis at the end to consolidate group takeaways.",
            )
        )

    if attendance.peak_occupant_count > 0 and attendance.confirmed_present_count < attendance.peak_occupant_count:
        transient = attendance.peak_occupant_count - attendance.confirmed_present_count
        suggestions.append(
            TeachingSuggestion(
                priority="INFO",
                category="Attendance Integrity",
                observation=f"{attendance.confirmed_present_count} sustained participants confirmed; {transient} transient detection(s) filtered.",
                suggestion="Sustained-presence filtering prevented temporary walk-ins or occlusions from skewing attendance logs.",
            )
        )

    if not suggestions:
        suggestions.append(
            TeachingSuggestion(
                priority="INFO",
                category="Balanced Session",
                observation=f"Balanced classroom rhythm observed (Mean Engagement Index: {dynamics.mean_engagement_index}/100).",
                suggestion="Continue current instructional pacing and periodic interactive checks.",
            )
        )

    return suggestions
