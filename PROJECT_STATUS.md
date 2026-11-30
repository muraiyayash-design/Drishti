# DRISHTI (दृष्टि) — Project Status

**Platform**: DRISHTI (दृष्टि)  
**Company**: ZERO SYNTAX  
**Product Category**: Multimodal Classroom Intelligence  
**Core Positioning**: Understanding classroom activity beyond attendance.  
**Current Milestone**: Milestone 2.6: Streamlit Deployment & Video Ingestion Ready (COMPLETED)  
**Last Updated**: November 2026  

---

## 1. Executive Summary

DRISHTI is an AI-powered multimodal classroom observation and intelligence platform developed by ZERO SYNTAX. The platform provides transparent, deterministic, and privacy-preserving insights into classroom dynamics without facial recognition, conversation eavesdropping, or speculative emotional/psychological guessing.

- **Milestone 1**: Authentic editorial landing page with 3D curved carousel and zero old branding.
- **Milestone 2**: Platform readiness audit and carousel interaction fix.
- **Milestone 2.1**: Local-first Python architecture (`drishti/core/`) and deterministic synthetic classroom telemetry generator.
- **Milestone 2.2**: Deterministic rule engine (`drishti/engine/rules.py`) mapping synchronized `PoseFrame` and `AcousticFrame` vectors to observable classroom operational activities.
- **Milestone 2.3**: Local SQLite session ledger (`drishti/storage/ledger.py`) for persistent, single-file relational storage of session metadata and chronological classifications.
- **Milestone 2.4**: Headless sensor feature extraction pipelines (`drishti/vision/` and `drishti/audio/`) converting raw image frames and audio chunks into strongly-typed `PoseFrame` and `AcousticFrame` objects via OpenCV, MediaPipe, and Librosa.
- **Milestone 2.5**: Unified observation integration pipeline (`drishti/pipeline/pipeline.py`) seamlessly orchestrating:  
  `Image Frames + Audio Chunks → Feature Extractors → Rule Engine → SQLite Ledger`.

---

## 2. Milestone 2.5 Implementation & Verification

### A. Architecture & Data Flow
- **Module**: `drishti/pipeline/pipeline.py`
- **Primary Classes**:
  - `ObservationPipeline`: High-level session-bound pipeline coordinating ingestion, extraction, rule evaluation, and persistent storage.
  - `PipelineStepResult`: Strongly-typed, immutable step summary returning `session_id`, `timestamp_seconds`, `frame_index`, `activity_category`, `pose_frame`, `acoustic_frame`, and `record`.
- **Pipeline Pipeline Cycle**:
  1. **Synchronized Ingestion**: Accepts raw image arrays (`image`) and PCM audio buffers (`audio_chunk`) tagged with physical timestamp offsets (`timestamp_seconds`).
  2. **Feature Extraction**:
     - Dispatches image to `VisualFeatureExtractor` (dense optical flow motion density + MediaPipe kinematic posture vectors).
     - Dispatches audio buffer to `AcousticFeatureExtractor` (RMS dB, silence fraction, spectral centroid, cadence bursts, turn-taking).
  3. **Deterministic Evaluation**: Evaluates extracted `PoseFrame` and `AcousticFrame` through `evaluate_classroom_activity()`.
  4. **Relational Persistence**: Commits the resulting `ActivityCategory` and metadata to the SQLite `classifications` table via `SessionLedger.record_classification()`.
  5. **Immediate RAM Scrubbing**: Raw pixel arrays and PCM audio buffers are discarded immediately after feature extraction.

### B. Core Methods
- `process_frame(image, audio_chunk, timestamp_seconds, frame_index=None, sample_rate=None) -> PipelineStepResult`: Executes single observation step.
- `get_history(start_time=None, end_time=None) -> List[ClassificationRecord]`: Queries session activity timeline with optional interval slicing.
- `reset() -> None`: Clears optical flow reference buffers and resets internal frame counters.
- `close() -> None`: Safely releases owned database handles and MediaPipe resources.
- `__enter__()` / `__exit__()`: Context manager protocol ensuring deterministic resource cleanup.

### C. Strict Privacy Guarantees & Non-Inference Adherence
- **Zero Raw Data Persistence**: Neither images, video streams, nor audio buffers are ever written to disk or caches.
- **Zero Facial Recognition or Biometrics**: Occupants are indexed only by transient kinematic slot identifiers (`slot_01`, `slot_02`, ...).
- **Zero Audio Surveillance**: No voice recordings, speech-to-text transcripts, or semantic keywords.
- **No Speculative Inference**: Classifications represent physical classroom arrangements (e.g. `QUIET_LECTURE`, `TRANSITION`, `GROUP_DISCUSSION`), never student emotions, attention, or engagement.

### D. Test Suite & Coverage
Executed via `pytest -v --cov=drishti`:
- **Total Tests Passed**: **76 / 76** across the entire platform.
- **Execution Time**: ~36.6 seconds.
- **Coverage Breakdown**:
  - `drishti/__init__.py`: **100%**
  - `drishti/audio/__init__.py`: **100%**
  - `drishti/audio/extractor.py`: **100%**
  - `drishti/core/__init__.py`: **100%**
  - `drishti/core/synthetic.py`: **98%**
  - `drishti/core/types.py`: **82%**
  - `drishti/engine/__init__.py`: **100%**
  - `drishti/engine/rules.py`: **100%**
  - `drishti/pipeline/__init__.py`: **100%**
  - `drishti/pipeline/pipeline.py`: **96%**
  - `drishti/storage/__init__.py`: **100%**
  - `drishti/storage/ledger.py`: **98%**
  - `drishti/vision/__init__.py`: **100%**
  - `drishti/vision/extractor.py`: **98%**
  - **TOTAL Package Coverage**: **95%** (699 / 732 statements).
- **Key Verified Behaviors (`tests/test_pipeline.py`)**:
  - Pipeline initialization with database path, Path object, or pre-existing `SessionLedger`.
  - Session creation and session metadata binding.
  - End-to-end synchronized execution producing valid `PipelineStepResult`.
  - Auto-incrementing frame indices and manual index overrides.
  - Scenario validation: High optical flow triggers `TRANSITION`; silent, steady room triggers `QUIET_LECTURE`.
  - State reset across observation epochs.
  - Comprehensive rejection of invalid inputs (non-ndarray images/audio, negative/non-finite timestamps, invalid frame indices, malformed session IDs).
  - Multi-session database persistence and verification after reopening the database file directly.

---

## 3. Platform Readiness Audit Matrix

| Module | Classification | Verified Repository Status |
| :--- | :--- | :--- |
| **1. Camera/video ingestion** | **Implemented & Tested** | Ingests synchronized image frames via `ObservationPipeline.process_frame()`. |
| **2. MediaPipe pose estimation** | **Implemented & Tested** | Headless pipeline in `VisualFeatureExtractor` using `pose_landmarker_lite.task`. |
| **3. OpenCV visual processing** | **Implemented & Tested** | Dense optical flow collective motion density in `VisualFeatureExtractor`. |
| **4. Librosa audio feature extraction** | **Implemented & Tested** | Acoustic cadence and energy extraction in `AcousticFeatureExtractor`. |
| **5. Deterministic rule evaluation** | **Implemented & Tested** | Pure Python deterministic engine in `drishti/engine/rules.py` (100% test coverage). |
| **6. Classroom session management** | **Implemented & Tested** | `ClassroomSimulationConfig`, `SyntheticClassroomGenerator`, `SyntheticClassroomSession` in `drishti/core/`. |
| **7. SQLite session storage** | **Implemented & Tested** | Local SQLite single-file ledger in `drishti/storage/ledger.py` (98% test coverage). |
| **8. Observation Pipeline Integration** | **Implemented & Tested** | Unified end-to-end orchestrator in `drishti/pipeline/pipeline.py` (96% test coverage). |
| **9. Privacy controls and data retention** | **Implemented & Tested** | In-memory RAM extraction only, immediate image/audio discarding, zero PII, zero facial recognition, zero audio recordings. |
| **10. Instructor dashboard & Video UI** | **Implemented & Tested** | Interactive Streamlit analytics application in `app.py` with video ingestion & SQLite auditing. |

---

## 4. Implementation Roadmap

1. **Milestone 2.1**: Local-First Core Architecture & Synthetic Classroom Data Generator (**COMPLETED**).
2. **Milestone 2.2**: Deterministic Rule Engine (Boolean matrix mapping) (**COMPLETED**).
3. **Milestone 2.3**: SQLite Session Ledger & Ephemeral Storage (**COMPLETED**).
4. **Milestone 2.4**: Headless Feature Extractors (MediaPipe & Librosa) (**COMPLETED**).
5. **Milestone 2.5**: Observation Pipeline Integration (**COMPLETED**).
6. **Milestone 2.6**: Streamlit Cloud Dashboard & Video Ingestion (`app.py`, `VideoStreamReader`) (**COMPLETED**).
7. **Milestone 3.0**: Real-Time RTSP/Camera Streaming & Hardware Sensor Ingestion.
