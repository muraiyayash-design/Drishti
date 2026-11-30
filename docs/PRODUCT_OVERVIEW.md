# DRISHTI (दृष्टि) — Product Overview

**Company**: ZERO SYNTAX  
**Product Name**: DRISHTI (Devanagari: दृष्टि)  
**Product Category**: Multimodal Classroom Intelligence  
**Core Positioning**: Understanding classroom activity beyond attendance.  
**Document Version**: 1.0 (Milestone 1 — Baseline)  

---

## 1. Product Vision & Philosophy

Modern education relies heavily on antiquated presence metrics. When an institution takes attendance, it marks a student as either present or absent. This binary ledger:

1. **Fails to capture pedagogical tempo**: It cannot indicate whether students are actively following an explanation, working through an individual problem, debating in collaborative breakout groups, or experiencing collective cognitive fatigue.
2. **Offers zero actionable feedback to educators**: Instructors must split their finite cognitive bandwidth between delivering complex material and manually scanning the room for disengagement or confusion.
3. **Invites invasive surveillance when over-engineered**: Legacy "smart classroom" solutions frequently overreach by employing invasive facial recognition, biometric identity profiling, or pseudo-scientific "emotion detection" AI that produces dubious, non-verifiable outputs.

**DRISHTI** establishes a fundamentally different paradigm: **Multimodal Classroom Intelligence without Biometric Surveillance**.

By observing classroom dynamics strictly through high-level kinematics and acoustic energy patterns—processed ephemerally and interpreted deterministically—DRISHTI equips instructors and institutions with verifiable session summaries while uncompromisingly respecting student privacy.

---

## 2. The Observation Gap: Five Classroom Dimensions

The platform addresses five fundamental blindspots inherent in traditional classroom record-keeping:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        THE OBSERVATION GAP                             │
├──────────────────────────┬─────────────────────────────────────────────┤
│ 01. Static Telemetry     │ Presence without participation; headcount   │
│     Limit                │ registers empty occupancy, not active tempo │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 02. Kinematic            │ Invisible physical engagement, posture      │
│     Blindspot            │ shifts, and spatial movement distribution   │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 03. Acoustic             │ Unrecorded dialogue bursts, collaborative   │
│     Cadence              │ hum, and pauses across the room             │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 04. Temporal             │ Undocumented transitions across lecture,    │
│     Drift                │ active discussion, and reflection intervals │
├──────────────────────────┼─────────────────────────────────────────────┤
│ 05. Cognitive            │ Human impossibility of simultaneously       │
│     Bandwidth            │ teaching complex concepts and cataloging    │
│                          │ room-level empirical behavior               │
└──────────────────────────┴─────────────────────────────────────────────┘
```

---

## 3. The Three Sensory Channels

DRISHTI synthesizes classroom dynamics through three parallel, orthogonal observation channels:

### 3.1 SEE (Visual Posture & Kinematics)
- **Role**: Continuously observes classroom physical orientation, gross motor activity, and spatial posture.
- **Underlying Technology Reference**: MediaPipe Pose estimation and OpenCV optical flow preprocessing.
- **Extracted Observable Metrics**:
  - Head pitch (tilt downward vs. level horizontal) and yaw (orientation toward board, podium, or peers).
  - Torso alignment and upright posture indicators.
  - Collective localized motion density (quiescence vs. active movement).
- **Privacy Boundary**:
  - **Zero Facial Recognition**: No facial landmark meshes or identity embeddings are ever constructed.
  - **Zero Identity Matching**: The system does not know *who* is sitting where; it only tracks aggregate spatial kinematics.

### 3.2 LISTEN (Acoustic Cadence & Signal)
- **Role**: Measures ambient classroom sound dynamics, conversational turn-taking, and room silence.
- **Underlying Technology Reference**: Librosa audio signal processing.
- **Extracted Observable Metrics**:
  - Root Mean Square (RMS) energy distribution across time windows.
  - Spectral flux and harmonic cadence denoting speech activity versus ambient silence.
  - Room noise floor variance and conversational cadence bursts.
- **Privacy Boundary**:
  - **Zero Speech-to-Text Transcription**: Words, phrases, and speech content are never transcribed.
  - **Zero Persistent Audio Recording**: Raw audio buffers reside only in volatile RAM for feature extraction (<100ms) and are immediately purged.

### 3.3 INTERPRET (Transparent Heuristic Logic)
- **Role**: Synthesizes the joint visual and acoustic streams into verifiable pedagogical session states.
- **Underlying Technology Reference**: Deterministic Rule-Based State Machine.
- **State Taxonomy**:
  - *Guided Lecture*: High forward head pitch/yaw towards podium + low ambient student audio + instructor dominant cadence.
  - *Individual Reflection / Written Exercise*: Moderate downward head pitch (>12°) + sustained acoustic quiescence (<38 dB) held over duration threshold (>45s).
  - *Collaborative Discourse / Active Breakout*: Distributed lateral head orientations + sustained acoustic cadence bursts across multiple spectral bands.
  - *Interactive Q&A*: Alternating localized speech bursts punctuated by collective silence intervals.
- **Privacy Boundary**:
  - **Zero Emotional Claims**: DRISHTI never claims to detect "happiness," "boredom," "confusion," or "frustration." It reports only physical, verifiable proxies.
  - **Zero Hallucinated Metrics**: All state outputs are 100% auditable through declarative boolean rules.

---

## 4. Ethical Discipline & Archival Charter

DRISHTI is built upon three non-negotiable operational principles:

1. **Ephemeral Edge Processing**:
   All media ingestion occurs exclusively in volatile RAM at the edge. Neither raw video frames nor raw audio waveforms are ever persisted to disk or transmitted across external network boundaries.
2. **Avoidance of Affective & Psychological Claims**:
   The platform categorically rejects pseudo-scientific attempts to infer emotional states, cognitive absorption, or mental capability from biometrics. We observe physical kinematics, not human interiority.
3. **Open & Calibratable Rules**:
   Every state classification is produced by documented, human-readable boolean thresholds that educators can audit, inspect, and adjust to suit specific pedagogical modalities (e.g., seminar vs. laboratory vs. traditional lecture).

---

## 5. Target Stakeholders & Value Proposition

- **Instructors**: Receive an objective, post-session Chronological Session Ledger highlighting how class time was partitioned across lecturing, discussion, and silent problem-solving.
- **Academic Leadership**: Obtain verifiable institutional indicators regarding classroom dynamics across courses without monitoring or surveilling individuals.
- **Students**: Learn in an environment where their physical presence and engagement contribute to continuous instructional refinement without surveillance or biometric tracking.
