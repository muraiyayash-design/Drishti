"""
DRISHTI Synthetic Classroom Generator
Deterministic simulation of multimodal classroom observations.

Generates synchronized streams of visual feature frames (30 FPS) and acoustic
feature frames (100 ms) across standardized instructional scenarios.

Notice:
- These are synthetic mathematical simulations for testing the deterministic
  state machine and storage ledger offline.
- Contains ZERO emotional or affective assumptions.
- Contains ZERO personally identifiable information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import numpy as np

from drishti.core.types import (
    AcousticFrame,
    ClassroomScenario,
    DataSource,
    PoseFrame,
    ScenarioEvent,
    SubjectPoseVector,
    SyntheticClassroomSession,
)


@dataclass(frozen=True)
class ScenarioParameters:
    """Statistical distribution parameters for an observable classroom scenario."""
    # Visual parameters
    mean_pitch_deg: float
    pitch_std_deg: float
    mean_yaw_deg: float
    yaw_std_deg: float
    mean_roll_deg: float
    roll_std_deg: float
    motion_density_mean: float
    motion_density_std: float
    torso_upright_mean: float
    
    # Acoustic parameters
    rms_energy_db_mean: float
    rms_energy_db_std: float
    spectral_flux_mean: float
    spectral_flux_std: float
    dominant_freq_hz_mean: float
    dominant_freq_hz_std: float
    silence_fraction_mean: float
    cadence_bursts_mean: float
    turn_taking_probability: float


# Ground-truth physical signal distributions for instructional scenarios
SCENARIO_PROFILES: dict[ClassroomScenario, ScenarioParameters] = {
    ClassroomScenario.QUIET_LECTURE: ScenarioParameters(
        mean_pitch_deg=-4.0,       # Slight downward gaze towards lectern/slides
        pitch_std_deg=3.5,
        mean_yaw_deg=0.0,          # Facing forward
        yaw_std_deg=4.0,
        mean_roll_deg=0.0,
        roll_std_deg=2.0,
        motion_density_mean=0.08,   # Low movement
        motion_density_std=0.03,
        torso_upright_mean=0.88,
        rms_energy_db_mean=-38.0,  # Moderate instructor voice
        rms_energy_db_std=3.0,
        spectral_flux_mean=0.22,
        spectral_flux_std=0.05,
        dominant_freq_hz_mean=320.0,# Single dominant voice fundamental
        dominant_freq_hz_std=40.0,
        silence_fraction_mean=0.68,
        cadence_bursts_mean=1.2,
        turn_taking_probability=0.05,
    ),
    ClassroomScenario.GROUP_DISCUSSION: ScenarioParameters(
        mean_pitch_deg=-8.0,
        pitch_std_deg=6.0,
        mean_yaw_deg=0.0,          # Bimodal/spread across peers
        yaw_std_deg=26.0,          # High lateral turns towards group peers
        mean_roll_deg=1.0,
        roll_std_deg=5.0,
        motion_density_mean=0.42,   # High interactive bodily movement
        motion_density_std=0.10,
        torso_upright_mean=0.72,
        rms_energy_db_mean=-22.0,  # Loud multi-source vocal acoustic energy
        rms_energy_db_std=4.0,
        spectral_flux_mean=0.65,   # Dynamic multi-speaker speech transitions
        spectral_flux_std=0.08,
        dominant_freq_hz_mean=480.0,
        dominant_freq_hz_std=90.0,
        silence_fraction_mean=0.18, # Minimal silence
        cadence_bursts_mean=4.8,   # Frequent speaker turns
        turn_taking_probability=0.85,
    ),
    ClassroomScenario.INDIVIDUAL_WORK: ScenarioParameters(
        mean_pitch_deg=-22.0,      # Deep downward head pitch (reading / writing on desks)
        pitch_std_deg=4.0,
        mean_yaw_deg=0.0,
        yaw_std_deg=3.0,
        mean_roll_deg=-0.5,
        roll_std_deg=2.5,
        motion_density_mean=0.04,   # Minimal movement
        motion_density_std=0.02,
        torso_upright_mean=0.65,   # Leaning slightly forward over desk
        rms_energy_db_mean=-52.0,  # Very quiet ambient noise floor
        rms_energy_db_std=2.5,
        spectral_flux_mean=0.08,
        spectral_flux_std=0.03,
        dominant_freq_hz_mean=180.0, # HVAC / room ambient low frequency
        dominant_freq_hz_std=25.0,
        silence_fraction_mean=0.92, # Dominant silence
        cadence_bursts_mean=0.1,
        turn_taking_probability=0.0,
    ),
    ClassroomScenario.TEACHER_LED_EXPLANATION: ScenarioParameters(
        mean_pitch_deg=-1.0,       # Looking directly at blackboard/teacher
        pitch_std_deg=3.0,
        mean_yaw_deg=0.0,
        yaw_std_deg=3.5,
        mean_roll_deg=0.0,
        roll_std_deg=2.0,
        motion_density_mean=0.12,
        motion_density_std=0.04,
        torso_upright_mean=0.90,
        rms_energy_db_mean=-28.0,  # Clear focused instructor delivery
        rms_energy_db_std=3.5,
        spectral_flux_mean=0.38,
        spectral_flux_std=0.06,
        dominant_freq_hz_mean=360.0,
        dominant_freq_hz_std=45.0,
        silence_fraction_mean=0.42,
        cadence_bursts_mean=2.4,
        turn_taking_probability=0.10,
    ),
    ClassroomScenario.TRANSITION: ScenarioParameters(
        mean_pitch_deg=-10.0,
        pitch_std_deg=12.0,
        mean_yaw_deg=0.0,
        yaw_std_deg=18.0,
        mean_roll_deg=0.0,
        roll_std_deg=6.0,
        motion_density_mean=0.68,   # Highest movement (standing, packing, shifting)
        motion_density_std=0.12,
        torso_upright_mean=0.75,
        rms_energy_db_mean=-26.0,  # Ambient movement rustling, chairs, chatter
        rms_energy_db_std=5.0,
        spectral_flux_mean=0.55,
        spectral_flux_std=0.10,
        dominant_freq_hz_mean=280.0,
        dominant_freq_hz_std=70.0,
        silence_fraction_mean=0.25,
        cadence_bursts_mean=3.2,
        turn_taking_probability=0.30,
    ),
}


@dataclass
class ClassroomSimulationConfig:
    """Configuration for synthetic classroom observation generator."""
    duration_seconds: float = 900.0        # Default 15 minutes (900 seconds)
    seed: int = 42                         # Random seed for exact reproducibility
    occupant_count: int = 24               # Number of simulated seated students/slots
    visual_fps: float = 30.0               # Visual sampling rate (frames/sec)
    acoustic_interval_sec: float = 0.1     # Acoustic frame period (100 ms)
    custom_events: Optional[Sequence[ScenarioEvent]] = None # Optional custom schedule

    def __post_init__(self) -> None:
        if self.duration_seconds <= 0.0:
            raise ValueError(f"duration_seconds ({self.duration_seconds}) must be greater than zero")
        if self.occupant_count < 1:
            raise ValueError(f"occupant_count ({self.occupant_count}) must be at least 1")
        if self.visual_fps <= 0.0 or self.visual_fps > 120.0:
            raise ValueError(f"visual_fps ({self.visual_fps}) must be between 1.0 and 120.0")
        if self.acoustic_interval_sec <= 0.0 or self.acoustic_interval_sec > 1.0:
            raise ValueError(f"acoustic_interval_sec ({self.acoustic_interval_sec}) must be between 0.001 and 1.0")


class SyntheticClassroomGenerator:
    """
    Deterministic Synthetic Multimodal Classroom Observation Generator.
    
    Generates time-synchronized visual (30 FPS) and acoustic (100 ms) telemetry
    representing realistic pedagogical classroom routines.
    """

    def __init__(self, config: Optional[ClassroomSimulationConfig] = None) -> None:
        self.config = config or ClassroomSimulationConfig()

    def _build_default_schedule(self, total_duration: float) -> List[ScenarioEvent]:
        """
        Creates a realistic pedagogical scenario schedule apportioned across total_duration.
        
        Default distribution:
        - 20% Teacher-led explanation
        - 25% Quiet lecture
        - 30% Individual work
        - 20% Group discussion
        - 5%  Transition between activities
        """
        durations = [
            0.20 * total_duration,  # TEACHER_LED_EXPLANATION
            0.25 * total_duration,  # QUIET_LECTURE
            0.30 * total_duration,  # INDIVIDUAL_WORK
            0.20 * total_duration,  # GROUP_DISCUSSION
            0.05 * total_duration,  # TRANSITION
        ]
        scenarios = [
            (ClassroomScenario.TEACHER_LED_EXPLANATION, "Instructor introduction and concept overview"),
            (ClassroomScenario.QUIET_LECTURE, "Classroom lecture with slide presentation"),
            (ClassroomScenario.INDIVIDUAL_WORK, "Students completing written exercises at desks"),
            (ClassroomScenario.GROUP_DISCUSSION, "Collaborative group problem-solving"),
            (ClassroomScenario.TRANSITION, "Session wrap-up and material pack-up"),
        ]

        events: List[ScenarioEvent] = []
        current_t = 0.0
        for i, (scen, desc) in enumerate(scenarios):
            dur = durations[i]
            # Ensure last scenario closes exactly at total_duration
            if i == len(scenarios) - 1:
                dur = max(0.001, total_duration - current_t)
            events.append(ScenarioEvent(
                start_seconds=current_t,
                duration_seconds=dur,
                scenario=scen,
                description=desc,
            ))
            current_t += dur

        return events

    def _get_active_scenario(self, t: float, events: Sequence[ScenarioEvent]) -> ClassroomScenario:
        """Finds the active scenario at timestamp t."""
        for ev in events:
            if ev.start_seconds <= t < ev.end_seconds:
                return ev.scenario
        return events[-1].scenario if events else ClassroomScenario.QUIET_LECTURE

    def generate_session(self, session_id: str = "SYNTH_SESSION_001") -> SyntheticClassroomSession:
        """
        Generates a complete, deterministic, time-synchronized synthetic classroom session.
        """
        rng = np.random.default_rng(self.config.seed)
        events = list(self.config.custom_events or self._build_default_schedule(self.config.duration_seconds))

        # Validate events fit within session duration
        if not events:
            raise ValueError("No scenario events scheduled for generation.")

        # Total frame counts
        total_visual_frames = math.ceil(self.config.duration_seconds * self.config.visual_fps)
        total_acoustic_frames = math.ceil(self.config.duration_seconds / self.config.acoustic_interval_sec)

        # 1. Generate Visual Stream (30 FPS)
        visual_dt = 1.0 / self.config.visual_fps
        pose_frames: List[PoseFrame] = []
        
        # Pre-assign individual student seat traits (e.g. slight individual head tilt biases)
        student_pitch_biases = rng.normal(0.0, 2.0, self.config.occupant_count)
        student_yaw_biases = rng.normal(0.0, 3.0, self.config.occupant_count)

        for f_idx in range(total_visual_frames):
            t_sec = round(f_idx * visual_dt, 4)
            scenario = self._get_active_scenario(t_sec, events)
            params = SCENARIO_PROFILES[scenario]

            # Natural temporal drift using slow sine modulation
            drift_pitch = 1.5 * math.sin(2 * math.pi * 0.05 * t_sec)
            drift_motion = 0.02 * math.cos(2 * math.pi * 0.03 * t_sec)

            # Generate individual student slot vectors
            subject_vectors: List[SubjectPoseVector] = []
            frame_pitches: List[float] = []
            frame_yaws: List[float] = []
            frame_rolls: List[float] = []

            for s_idx in range(self.config.occupant_count):
                slot_id = f"slot_{s_idx + 1:02d}"
                # Base parameters + student bias + random noise
                p_pitch = float(np.clip(
                    params.mean_pitch_deg + student_pitch_biases[s_idx] + drift_pitch + rng.normal(0.0, params.pitch_std_deg),
                    -90.0, 90.0
                ))
                p_yaw = float(np.clip(
                    params.mean_yaw_deg + student_yaw_biases[s_idx] + rng.normal(0.0, params.yaw_std_deg),
                    -90.0, 90.0
                ))
                p_roll = float(np.clip(
                    params.mean_roll_deg + rng.normal(0.0, params.roll_std_deg),
                    -90.0, 90.0
                ))
                p_torso = float(np.clip(
                    params.torso_upright_mean + rng.normal(0.0, 0.05),
                    0.0, 1.0
                ))
                p_mot = float(np.clip(
                    params.motion_density_mean + drift_motion + rng.normal(0.0, params.motion_density_std),
                    0.0, 1.0
                ))

                subject_vectors.append(SubjectPoseVector(
                    slot_id=slot_id,
                    head_pitch_deg=p_pitch,
                    head_yaw_deg=p_yaw,
                    head_roll_deg=p_roll,
                    torso_upright_ratio=p_torso,
                    movement_intensity=p_mot,
                ))
                frame_pitches.append(p_pitch)
                frame_yaws.append(p_yaw)
                frame_rolls.append(p_roll)

            mean_pitch = float(np.mean(frame_pitches))
            mean_yaw = float(np.mean(frame_yaws))
            mean_roll = float(np.mean(frame_rolls))
            col_motion = float(np.clip(
                params.motion_density_mean + drift_motion + rng.normal(0.0, params.motion_density_std * 0.5),
                0.0, 1.0
            ))

            pose_frames.append(PoseFrame(
                timestamp_seconds=t_sec,
                frame_index=f_idx,
                mean_pitch_deg=mean_pitch,
                mean_yaw_deg=mean_yaw,
                mean_roll_deg=mean_roll,
                collective_motion_density=col_motion,
                active_occupant_count=self.config.occupant_count,
                subject_vectors=tuple(subject_vectors),
                data_source=DataSource.SYNTHETIC_SIMULATION,
            ))

        # 2. Generate Acoustic Stream (100 ms intervals)
        acoustic_dt = self.config.acoustic_interval_sec
        acoustic_frames: List[AcousticFrame] = []

        for a_idx in range(total_acoustic_frames):
            t_sec = round(a_idx * acoustic_dt, 4)
            scenario = self._get_active_scenario(t_sec, events)
            params = SCENARIO_PROFILES[scenario]

            # Acoustic cadence oscillations
            acoustic_drift = 2.0 * math.sin(2 * math.pi * 0.1 * t_sec)

            rms_db = float(np.clip(
                params.rms_energy_db_mean + acoustic_drift + rng.normal(0.0, params.rms_energy_db_std),
                -90.0, 0.0
            ))
            flux = float(np.clip(
                params.spectral_flux_mean + rng.normal(0.0, params.spectral_flux_std),
                0.0, 1.0
            ))
            freq = float(np.clip(
                params.dominant_freq_hz_mean + rng.normal(0.0, params.dominant_freq_hz_std),
                0.0, 8000.0
            ))
            silence = float(np.clip(
                params.silence_fraction_mean + rng.normal(0.0, 0.05),
                0.0, 1.0
            ))
            bursts = float(np.clip(
                params.cadence_bursts_mean + rng.normal(0.0, 0.3),
                0.0, 10.0
            ))
            turn_taking = bool(rng.random() < params.turn_taking_probability)

            acoustic_frames.append(AcousticFrame(
                timestamp_seconds=t_sec,
                frame_index=a_idx,
                rms_energy_db=rms_db,
                spectral_flux=flux,
                dominant_frequency_hz=freq,
                silence_fraction=silence,
                speech_cadence_bursts=bursts,
                turn_taking_active=turn_taking,
                data_source=DataSource.SYNTHETIC_SIMULATION,
            ))

        return SyntheticClassroomSession(
            session_id=session_id,
            duration_seconds=self.config.duration_seconds,
            seed=self.config.seed,
            events=tuple(events),
            pose_frames=tuple(pose_frames),
            acoustic_frames=tuple(acoustic_frames),
            data_source=DataSource.SYNTHETIC_SIMULATION,
        )
