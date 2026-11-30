"""
DRISHTI Core Types — Multimodal Classroom Intelligence
Core data structures for physical classroom kinematics and acoustic cadence.

Design Principles:
- Strictly observable physical signals (head angles, movement density, acoustic energy).
- ZERO psychological or emotional guesswork (no "boredom", "distraction", "engagement").
- ZERO personally identifiable information (PII) or biometric facial markers.
- Explicit physical units (degrees, decibels, Hertz, normalized ratios).
- Strict validation of ranges.
- Explicit provenance tagging: SYNTHETIC_SIMULATION vs. HARDWARE_SENSOR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class DataSource(str, Enum):
    """Provenance marker strictly distinguishing synthetic data from physical hardware."""
    SYNTHETIC_SIMULATION = "SYNTHETIC_SIMULATION"
    HARDWARE_SENSOR = "HARDWARE_SENSOR"


class ObservationModality(str, Enum):
    """Sensory modalities observed by the DRISHTI platform."""
    SEE = "SEE"          # Visual kinematics and posture vectors
    LISTEN = "LISTEN"    # Acoustic cadence and energy distributions
    INTERPRET = "INTERPRET"  # Deterministic state evaluation


class ClassroomScenario(str, Enum):
    """
    Pedagogical classroom operational activities.
    These describe structured instructional activities, NOT student mental states.
    """
    QUIET_LECTURE = "QUIET_LECTURE"                  # Focused listening, downward/forward posture, low sound floor
    GROUP_DISCUSSION = "GROUP_DISCUSSION"            # Mutual head yaw turns, high acoustic cadence bursts
    INDIVIDUAL_WORK = "INDIVIDUAL_WORK"              # Sustained downward pitch (reading/writing), low sound floor
    TEACHER_LED_EXPLANATION = "TEACHER_LED_EXPLANATION" # High forward head alignment, sustained instructor audio
    TRANSITION = "TRANSITION"                        # High bodily movement density, shifting acoustic patterns


@dataclass(frozen=True)
class SubjectPoseVector:
    """
    Anonymous kinematic vector for an observed classroom seat/slot.
    
    Contains NO biometric facial landmarks, emotion classifications, or identity hashes.
    Uses anonymous slot indices (e.g., 'slot_01', 'slot_02').
    """
    slot_id: str
    head_pitch_deg: float      # Downward (-) / Upward (+) head tilt [-90.0, 90.0]
    head_yaw_deg: float        # Left (-) / Right (+) head rotation [-90.0, 90.0]
    head_roll_deg: float       # Lateral tilt [-90.0, 90.0]
    torso_upright_ratio: float # Normalized verticality of upper body [0.0, 1.0]
    movement_intensity: float  # Normalized frame-to-frame optical motion [0.0, 1.0]

    def __post_init__(self) -> None:
        if not (-90.0 <= self.head_pitch_deg <= 90.0):
            raise ValueError(f"head_pitch_deg ({self.head_pitch_deg}) must be in range [-90.0, 90.0]")
        if not (-90.0 <= self.head_yaw_deg <= 90.0):
            raise ValueError(f"head_yaw_deg ({self.head_yaw_deg}) must be in range [-90.0, 90.0]")
        if not (-90.0 <= self.head_roll_deg <= 90.0):
            raise ValueError(f"head_roll_deg ({self.head_roll_deg}) must be in range [-90.0, 90.0]")
        if not (0.0 <= self.torso_upright_ratio <= 1.0):
            raise ValueError(f"torso_upright_ratio ({self.torso_upright_ratio}) must be in range [0.0, 1.0]")
        if not (0.0 <= self.movement_intensity <= 1.0):
            raise ValueError(f"movement_intensity ({self.movement_intensity}) must be in range [0.0, 1.0]")


@dataclass(frozen=True)
class PoseFrame:
    """
    Visual feature frame sampled at 30 FPS (nominal period: ~33.33 ms).
    
    Captures collective classroom posture distributions and room-wide motion density.
    Never stores raw video frames, images, or facial recognition embeddings.
    """
    timestamp_seconds: float
    frame_index: int
    mean_pitch_deg: float       # Room-wide average head pitch [-90.0, 90.0]
    mean_yaw_deg: float         # Room-wide average head yaw [-90.0, 90.0]
    mean_roll_deg: float        # Room-wide average head roll [-90.0, 90.0]
    collective_motion_density: float # Aggregate motion magnitude [0.0, 1.0]
    active_occupant_count: int  # Number of visible seated slots [0, 200]
    subject_vectors: Tuple[SubjectPoseVector, ...] = field(default_factory=tuple)
    data_source: DataSource = DataSource.SYNTHETIC_SIMULATION

    def __post_init__(self) -> None:
        if self.timestamp_seconds < 0.0:
            raise ValueError(f"timestamp_seconds ({self.timestamp_seconds}) cannot be negative")
        if self.frame_index < 0:
            raise ValueError(f"frame_index ({self.frame_index}) cannot be negative")
        if not (-90.0 <= self.mean_pitch_deg <= 90.0):
            raise ValueError(f"mean_pitch_deg ({self.mean_pitch_deg}) must be in range [-90.0, 90.0]")
        if not (-90.0 <= self.mean_yaw_deg <= 90.0):
            raise ValueError(f"mean_yaw_deg ({self.mean_yaw_deg}) must be in range [-90.0, 90.0]")
        if not (-90.0 <= self.mean_roll_deg <= 90.0):
            raise ValueError(f"mean_roll_deg ({self.mean_roll_deg}) must be in range [-90.0, 90.0]")
        if not (0.0 <= self.collective_motion_density <= 1.0):
            raise ValueError(f"collective_motion_density ({self.collective_motion_density}) must be in range [0.0, 1.0]")
        if self.active_occupant_count < 0:
            raise ValueError(f"active_occupant_count ({self.active_occupant_count}) cannot be negative")


@dataclass(frozen=True)
class AcousticFrame:
    """
    Acoustic feature frame sampled at 100 ms intervals (10 Hz).
    
    Measures acoustic energy distribution and dialogue cadence.
    Zero lexical transcription, conversation recording, or speech-to-text storage.
    """
    timestamp_seconds: float
    frame_index: int
    rms_energy_db: float        # Root Mean Square energy in dB relative to full-scale [-90.0, 0.0]
    spectral_flux: float        # Rate of spectral change [0.0, 1.0]
    dominant_frequency_hz: float # Dominant spectral frequency [0.0, 8000.0]
    silence_fraction: float     # Fraction of silence in window [0.0, 1.0]
    speech_cadence_bursts: float # Rate of dialogue turns / energy onsets [0.0, 10.0] per sec
    turn_taking_active: bool    # Boolean flag indicating multi-source dialogue
    data_source: DataSource = DataSource.SYNTHETIC_SIMULATION

    def __post_init__(self) -> None:
        if self.timestamp_seconds < 0.0:
            raise ValueError(f"timestamp_seconds ({self.timestamp_seconds}) cannot be negative")
        if self.frame_index < 0:
            raise ValueError(f"frame_index ({self.frame_index}) cannot be negative")
        if not (-90.0 <= self.rms_energy_db <= 0.0):
            raise ValueError(f"rms_energy_db ({self.rms_energy_db}) must be in range [-90.0, 0.0]")
        if not (0.0 <= self.spectral_flux <= 1.0):
            raise ValueError(f"spectral_flux ({self.spectral_flux}) must be in range [0.0, 1.0]")
        if not (0.0 <= self.dominant_frequency_hz <= 8000.0):
            raise ValueError(f"dominant_frequency_hz ({self.dominant_frequency_hz}) must be in range [0.0, 8000.0]")
        if not (0.0 <= self.silence_fraction <= 1.0):
            raise ValueError(f"silence_fraction ({self.silence_fraction}) must be in range [0.0, 1.0]")
        if not (0.0 <= self.speech_cadence_bursts <= 10.0):
            raise ValueError(f"speech_cadence_bursts ({self.speech_cadence_bursts}) must be in range [0.0, 10.0]")


@dataclass(frozen=True)
class ScenarioEvent:
    """
    Scheduled pedagogical scenario event during a classroom session.
    """
    start_seconds: float
    duration_seconds: float
    scenario: ClassroomScenario
    description: str

    @property
    def end_seconds(self) -> float:
        return self.start_seconds + self.duration_seconds

    def __post_init__(self) -> None:
        if self.start_seconds < 0.0:
            raise ValueError(f"start_seconds ({self.start_seconds}) cannot be negative")
        if self.duration_seconds <= 0.0:
            raise ValueError(f"duration_seconds ({self.duration_seconds}) must be greater than zero")


@dataclass(frozen=True)
class SyntheticClassroomSession:
    """
    Complete synchronized synthetic classroom observation session.
    
    Contains aligned streams of visual (30 FPS) and acoustic (100 ms) feature frames.
    """
    session_id: str
    duration_seconds: float
    seed: int
    events: Tuple[ScenarioEvent, ...]
    pose_frames: Tuple[PoseFrame, ...]
    acoustic_frames: Tuple[AcousticFrame, ...]
    data_source: DataSource = DataSource.SYNTHETIC_SIMULATION

    @property
    def visual_fps(self) -> float:
        return 30.0

    @property
    def acoustic_interval_seconds(self) -> float:
        return 0.1

    def __post_init__(self) -> None:
        if self.duration_seconds <= 0.0:
            raise ValueError(f"duration_seconds ({self.duration_seconds}) must be greater than zero")
