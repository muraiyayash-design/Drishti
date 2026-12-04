# DRISHTI (दृष्टि) — Multimodal Classroom Intelligence

> **Understanding classroom activity beyond attendance.**  
> Developed by **ZERO SYNTAX**.

---

## Live Demo & Presentation Videos

- **Live Web App (Streamlit Cloud):** [https://drishti-classroom.streamlit.app/](https://drishti-classroom.streamlit.app/)
- **Formal Presentation (AI Narrator Voice):** [Watch on Google Drive (`AI edited voice.mp4`)](https://drive.google.com/file/d/11lj0Cw81kLO0gypzWHrMAnwT3K10Cyqj/view?usp=sharing)
- **Formal Presentation (Cleaned Real Voice):** [Watch on Google Drive (`real voice.mp4`)](https://drive.google.com/file/d/1DPeQkh5_8FabTQ1gK_FquNKOVh7_1nsn/view?usp=sharing)

---

## About DRISHTI

**DRISHTI** (Devanagari: **दृष्टि**, meaning *vision* or *insight*) is an AI-powered multimodal classroom observation and intelligence platform. 

Traditional attendance logs only record whether a student is seated in a room. They cannot explain the human rhythm of the space: whether students are engaged in individual reflection, participating in group discourse, following a lecture, or experiencing instructional fatigue.

DRISHTI observes classrooms through three parallel, non-invasive sensory modalities—**SEE**, **LISTEN**, and **INTERPRET**—synthesizing room dynamics with mathematical certainty while strictly protecting personal privacy.

### Core Architectural Pillars

1. **SEE (Visual Posture & Kinematics)**: Optical tracking of posture orientation, head pitch/yaw, and collective movement density via MediaPipe and OpenCV. Zero facial recognition or identity markers captured.
2. **LISTEN (Acoustic Cadence)**: Acoustic energy distribution, turn-taking tempo, and conversational hum via Librosa. Zero lexical recording, audio storage, or speech-to-text transcription.
3. **INTERPRET (Deterministic Logic)**: Direct mapping of observable signals into verifiable pedagogical states through transparent boolean rules. Zero probabilistic guessing, hallucinated metrics, or pseudo-scientific emotion detection.

---

## Design System & Aesthetic

DRISHTI embraces an **Indian-inspired identity with a globally professional, cinematic archival appearance**:

- **Palette**: Dark soot canvas (`#171717`), carbonized paper cards (`#1f1f1f`), unbleached raw ivory text (`#E9E3D7`), aged concrete metadata (`#9B958A`), and restrained archival-red accents (`#8C302B`).
- **Typography**: 
  - **Newsreader**: Editorial serif for authoritative headlines.
  - **Geist**: Clean grotesk sans for narrative and documentation.
  - **JetBrains Mono**: Fixed-pitch monospaced font for telemetry, metrics, and slates.
- **Interactivity**:
  - 3D curved horizontal carousel displaying the five dimensions of the classroom observation gap.
  - Seamless card click-to-focus with strict gesture disambiguation (dragging never triggers accidental navigation).
  - Smooth keyframe transitions, scroll reveal animations, and reduced-motion accessibility.
  - Edge-blended hero visual matching the `#171717` matte background seamlessly.

---

## Project Structure

```
Drishti/
├── drishti/                     # Core Python Backend Package
│   ├── __init__.py              # Package exports (v0.2.5)
│   ├── core/                    # Core telemetry & simulation modules
│   │   ├── types.py             # Typed dataclasses (PoseFrame, AcousticFrame, Scenarios)
│   │   └── synthetic.py         # Deterministic synthetic classroom observation generator
│   ├── engine/                  # Pedagogical rule evaluation
│   │   └── rules.py             # Deterministic boolean rule engine (ActivityCategory)
│   ├── storage/                 # Persistence layer
│   │   └── ledger.py            # Local SQLite session ledger (zero PII, single file)
│   ├── vision/                  # Visual processing
│   │   └── extractor.py         # OpenCV optical flow & MediaPipe PoseLandmarker
│   ├── audio/                   # Acoustic processing
│   │   └── extractor.py         # Librosa acoustic cadence & energy extractor
│   ├── pipeline/                # End-to-end integration
│   │   └── pipeline.py          # ObservationPipeline & PipelineStepResult
│   └── models/                  # Offline edge models
│       └── pose_landmarker_lite.task # Official Google MediaPipe CPU model bundle
├── tests/                       # Automated Pytest Suite (76 passing tests, 95% coverage)
│   ├── test_synthetic.py        # Deterministic simulation generator tests
│   ├── test_rules.py            # Rule engine classification tests
│   ├── test_ledger.py           # SQLite ledger persistence tests
│   ├── test_extractors.py       # OpenCV & Librosa extractor tests
│   └── test_pipeline.py         # End-to-end ObservationPipeline integration tests
├── index.html                   # Editorial landing page with 3D carousel
├── assets/                      # Production visual assets
├── docs/                        # Architectural & product documentation
├── reference/                   # Upstream design references & tokens
├── requirements.txt             # Verified dependencies (Python 3.13)
├── PROJECT_STATUS.md            # Verified implementation status ledger & roadmap
└── README.md                    # Project documentation
```

---

## Backend Setup & Virtual Environment

DRISHTI uses Python 3.13 with an isolated virtual environment.

### 1. Create & Activate Virtual Environment

**Windows PowerShell:**
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

Install the minimal dependencies for Milestone 2.1:
```powershell
pip install -r requirements.txt
```

### 3. Run Automated Tests

Execute the unit tests and coverage report:
```powershell
pytest -v --cov=drishti
```

---

## Synthetic Classroom Generator Usage

The synthetic generator produces synchronized 30 FPS visual feature frames and 100 ms acoustic frames across realistic instructional routines:

```python
from drishti.core.synthetic import ClassroomSimulationConfig, SyntheticClassroomGenerator

# Configure a 15-minute deterministic simulation
config = ClassroomSimulationConfig(
    duration_seconds=900.0,  # 15 minutes
    occupant_count=24,        # 24 student slots
    seed=42,                  # Exact bitwise reproducibility
    visual_fps=30.0,
    acoustic_interval_sec=0.1
)

generator = SyntheticClassroomGenerator(config)
session = generator.generate_session("SESSION_2026_001")

print(f"Generated {len(session.pose_frames)} visual frames (30 FPS)")
print(f"Generated {len(session.acoustic_frames)} acoustic frames (10 Hz)")
```

### Included Simulation Scenarios
1. `QUIET_LECTURE`: Low motion, forward-facing posture, moderate instructor sound floor.
2. `GROUP_DISCUSSION`: High lateral head turns (bimodal yaw), elevated motion, active multi-source turn-taking dialogue.
3. `INDIVIDUAL_WORK`: Deep downward head pitch (reading/writing), minimal motion, quiet silence floor.
4. `TEACHER_LED_EXPLANATION`: Upright forward alignment, clear single-speaker cadence bursts.
5. `TRANSITION`: High kinetic movement density, shuffling acoustics, broad orientation dispersion.

---

## Quick Start (Viewing the Landing Page)

The landing page is self-contained with Tailwind Play CDN, Google Fonts, and local asset references. You can launch it using any static HTTP server:

```powershell
python -m http.server 8088
```
Then open [http://localhost:8088](http://localhost:8088) in your browser.

---

## Implementation Roadmap

1. **Milestone 2.1**: Local-First Core Architecture & Synthetic Classroom Data Generator (**COMPLETED**).
2. **Milestone 2.2**: Deterministic Rule Engine (Boolean matrix mapping) (**COMPLETED**).
3. **Milestone 2.3**: SQLite Session Ledger & Ephemeral Storage (**COMPLETED**).
4. **Milestone 2.4**: Headless Feature Extractors (MediaPipe & Librosa) (**COMPLETED**).
5. **Milestone 2.5**: Observation Pipeline Integration (**COMPLETED**).
6. **Milestone 3.0**: Real-Time Streaming & Hardware Device Ingestion.

---

## License & Ownership

&copy; 2026 **ZERO SYNTAX**. All rights reserved.  
*DRISHTI (दृष्टि) — Multimodal Classroom Intelligence.*
