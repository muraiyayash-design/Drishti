# DRISHTI (दृष्टि) — Technical Architecture

**Company**: ZERO SYNTAX  
**Product**: DRISHTI (दृष्टि)  
**System Specification**: Technical Architecture & Conceptual Pipeline  
**Document Version**: 1.0 (Milestone 1 — Baseline)  

---

## 1. Architectural Philosophy

DRISHTI is engineered around four core technical tenets:
1. **Zero Disk Media Persistence**: Ingested audio and video frames remain solely in volatile RAM and are overwritten immediately upon feature calculation.
2. **Headless Extraction**: Raw visual and acoustic frames are decoupled immediately from semantic content, producing low-dimensional geometric and spectral tensors.
3. **Deterministic Heuristics**: State evaluation is executed by an explicit boolean state machine rather than opaque black-box neural networks.
4. **Auditable Session Ledgers**: Outputs take the form of lightweight time-series ledgers detailing aggregated session states, ready for dashboard visualization.

---

## 2. Conceptual 4-Stage Processing Pipeline

```
  ┌─────────────────────────────────────────────────────────────┐
  │                   STAGE 01: EPHEMERAL INGESTION             │
  │  Standard RTSP/UVC Video Stream   |   Ambient Mic Stream    │
  │  • Ring buffer in volatile RAM     • Audio chunk buffer     │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                  STAGE 02: HEADLESS EXTRACTION              │
  │  OpenCV + MediaPipe               |   Librosa Signal DSP    │
  │  • Frame diff / optical flow      • RMS energy calculation  │
  │  • 33-point skeletal landmarks    • Spectral flux / band dB │
  │  • Head pitch/yaw elevation       • Turn-taking cadence     │
  │  ==> Raw frames flushed in <16ms  ==> Raw audio wiped in RAM│
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                   STAGE 03: RULE EVALUATION                 │
  │               Deterministic State Machine                   │
  │  • Declarative boolean matrix evaluation                     │
  │  • Threshold comparisons (angle thresholds, dB ceilings)   │
  │  • Minimum duration hold filters (hysteresis debounce)      │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                   STAGE 04: SESSION LEDGER                  │
  │               Instructor Presentation Layer                 │
  │  • Chronological timeline intervals (Lecture, Group, Silent)│
  │  • Talk-ratio and cadence distribution metrics              │
  │  • Streamlit / Web native telemetry interface               │
  └─────────────────────────────────────────────────────────────┘
```

---

## 3. Technology Stack Specification

| Component | Library / Runtime | Operational Role | Data Retention |
| :--- | :--- | :--- | :--- |
| **Vision Preprocessing** | OpenCV (C++ / Python bindings) | Spatial frame balancing, optical flow motion density, ROI cropping | Volatile buffer only (<16ms) |
| **Kinematic Estimation** | Google MediaPipe Pose | 33-point body landmark extraction, torso vector, head pitch & yaw angles | Landmarks extracted; pixel frame discarded |
| **Acoustic Signal DSP** | Librosa / NumPy | RMS energy estimation, zero-crossing rate, spectral flux calculation | Audio flushed after feature tensor generation |
| **State Inference** | Python 3.11 State Machine | Deterministic rule matrix evaluating boolean conditions across time windows | Lightweight state log (in-memory) |
| **Ledger Storage** | SQLite / JSONL | Immutable append-only log of timestamped pedagogical state transitions | Compact tabular session record |
| **Presentation Layer** | Modern Web / Streamlit | Responsive dashboard rendering timeline distribution charts and summary cards | Read-only rendering |

---

## 4. Deterministic State Matrix Specification

Instead of probabilistic guesswork, DRISHTI uses explicit boolean conditions. A representative state rule definition:

### Rule: Individual Reflection / Written Work
```python
def evaluate_individual_reflection(kinematics, acoustics, state_history):
    """
    Evaluates whether the room has entered an Individual Reflection state.
    - Head pitch tilted downward (> 12 degrees)
    - Low acoustic energy (< 38 dB RMS)
    - Minimum continuous condition hold duration >= 45 seconds
    """
    is_downward_head_pitch = kinematics.mean_head_pitch < -12.0  # degrees
    is_quiet_environment = acoustics.rms_db < 38.0              # decibels
    is_low_gross_motion = kinematics.motion_energy < 0.15       # normalized [0, 1]

    raw_condition = is_downward_head_pitch and is_quiet_environment and is_low_gross_motion

    if raw_condition:
        state_history.increment_condition_hold("INDIVIDUAL_REFLECTION")
    else:
        state_history.reset_condition_hold("INDIVIDUAL_REFLECTION")

    if state_history.get_hold_duration("INDIVIDUAL_REFLECTION") >= 45.0:
        return "INDIVIDUAL_REFLECTION"
    return None
```

### State Taxonomy & Precedence
1. **Guided Lecture**: Instructor voice activity sustained + student posture oriented forward.
2. **Collaborative Discourse**: Distributed multi-point head orientations + elevated acoustic energy with conversational cadence bursts.
3. **Individual Reflection**: Downward head pitch across majority + sustained room quiescence.
4. **Interactive Q&A**: Alternating single-speaker bursts + rapid peer head reorientation.
5. **Session Transition / Pause**: High gross spatial movement + irregular acoustic dispersion.

---

## 5. Security & Privacy Guarantees

1. **Air-Gapped Capable**: The entire pipeline runs on-premise on modest edge hardware (CPU or low-tier GPU).
2. **No Biometric Encodings**: MediaPipe pose coordinates represent relative skeletal geometry without facial feature mapping or biometric matching.
3. **No Lexical Capture**: Audio is sampled for energy envelope, zero-crossing, and spectral flux; no speech-to-text models or phonetic decoders exist in the binary path.
4. **Audit Trail**: Every ledger state references the specific sensor threshold rule that triggered it.

---

## 6. Implementation Milestones & Roadmap

- **Milestone 1 (Current)**: Project Initialization, Editorial Archival Landing Page (`index.html`), 3D Carousel Physics, Responsive Layouts, and Foundational Documentation.
- **Milestone 2 (Planned)**: Ephemeral Camera Capture & MediaPipe Pose Landmark Ingestion Module.
- **Milestone 3 (Planned)**: Librosa-powered Volatile Acoustic DSP & Cadence Extraction Module.
- **Milestone 4 (Planned)**: Deterministic State Machine Engine with Debounced Transition Filters.
- **Milestone 5 (Planned)**: Instructor Telemetry Dashboard & Chronological Session Ledger Visualizer.
