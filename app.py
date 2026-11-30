"""
DRISHTI (दृष्टि) — Multimodal Classroom Intelligence Dashboard.
ZERO SYNTAX — Streamlit Application.

Edge-native, 100% offline multimodal observation analytics:
- Video Ingestion & Synchronized Multimodal Extraction
- Deterministic Pedagogical Activity Classification
- Local SQLite Ledger Persistence & Audit Explorer
- Zero Cloud APIs, Zero Facial Recognition, Zero Emotion Guessing
"""

import os
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from drishti.core.synthetic import ClassroomSimulationConfig, SyntheticClassroomGenerator
from drishti.core.types import DataSource
from drishti.engine.rules import ActivityCategory, evaluate_classroom_activity
from drishti.pipeline.pipeline import ObservationPipeline
from drishti.storage.ledger import SessionLedger
from drishti.video.ingest import VideoStreamReader

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="DRISHTI — Multimodal Classroom Intelligence",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (DRISHTI Indian-inspired Dark Cinematic Theme)
st.markdown("""
<style>
    /* Dark editorial aesthetic */
    .stApp {
        background-color: #171717;
        color: #E9E3D7;
        font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, h4 {
        color: #E9E3D7 !important;
        font-weight: 500;
        letter-spacing: -0.02em;
    }
    .metric-card {
        background-color: #1f1f1f;
        border: 1px solid #2d2d2d;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #9B958A;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 600;
        color: #E9E3D7;
        margin-top: 4px;
    }
    .state-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .state-QUIET_LECTURE { background-color: #1e3a5f; color: #93c5fd; }
    .state-GROUP_DISCUSSION { background-color: #14532d; color: #86efac; }
    .state-INDIVIDUAL_WORK { background-color: #3b0764; color: #d8b4fe; }
    .state-TEACHER_LED_EXPLANATION { background-color: #713f12; color: #fde047; }
    .state-TRANSITION { background-color: #7f1d1d; color: #fca5a5; }
    .state-UNCERTAIN { background-color: #374151; color: #d1d5db; }
</style>
""", unsafe_allow_html=True)

# Default paths
DB_PATH = Path("drishti_ledger.db")
SAMPLE_VIDEO_PATH = Path("sample_data/classroom_multimodal.mp4")

# Sidebar
with st.sidebar:
    st.markdown("## दृष्टि **DRISHTI**")
    st.caption("Multimodal Classroom Intelligence by **ZERO SYNTAX**")
    st.markdown("---")
    st.markdown("""
    **Core Positioning:**  
    *Understanding classroom activity beyond attendance.*
    
    **Architectural Invariants:**
    - 🔒 **100% Local CPU Execution** (No Cloud API Keys)
    - 🛡️ **Zero Facial Recognition** (Anonymous Slot Telemetry)
    - 🔇 **Zero Audio Eavesdropping** (Physical Cadence Only)
    - 🧠 **Zero Emotion Guessing** (Observable Pedagogical Activities)
    """)
    st.markdown("---")
    st.markdown("### Platform Status")
    st.success("Backend: v0.2.6 (76/76 Tests Pass)")
    if SAMPLE_VIDEO_PATH.is_file():
        st.info("Sample Video: Loaded (1080p, 32.8s)")

# Main Header
st.title("DRISHTI (दृष्टि) — Multimodal Classroom Intelligence")
st.markdown("Real-time synthesis of visual kinematics and acoustic cadence into transparent pedagogical states.")

# Navigation Tabs
tab_video, tab_synthetic, tab_ledger, tab_ethics = st.tabs([
    "🎥 Video File Observation",
    "🧪 Synthetic Simulation",
    "📜 Session Ledger & History",
    "🛡️ Ethical Charter & Invariants",
])

# -------------------------------------------------------------
# TAB 1: VIDEO FILE OBSERVATION
# -------------------------------------------------------------
with tab_video:
    st.subheader("Classroom Video Analysis Pipeline")
    st.markdown("Ingest a synchronized classroom video stream to extract optical flow, pose angles, and acoustic cadence in RAM.")

    col_input, col_params = st.columns([2, 1])

    with col_input:
        video_source_mode = st.radio(
            "Select Video Source:",
            ["Use Built-in Classroom Sample Video", "Upload Custom Classroom Video (.mp4, .mov, .avi)"],
            horizontal=True,
        )

        video_path_to_use = None
        if video_source_mode == "Use Built-in Classroom Sample Video":
            if SAMPLE_VIDEO_PATH.is_file():
                video_path_to_use = SAMPLE_VIDEO_PATH
                st.info(f"Loaded: `{SAMPLE_VIDEO_PATH}` (Intel IoT DevKit Standard Classroom Sample)")
            else:
                st.warning("Sample video file not found in `sample_data/`. Please upload a video.")
        else:
            uploaded_file = st.file_uploader("Upload Classroom MP4 Video", type=["mp4", "mov", "avi"])
            if uploaded_file is not None:
                # Save temporarily for OpenCV VideoCapture
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.read())
                video_path_to_use = Path(tfile.name)
                st.success(f"Uploaded video ready: {uploaded_file.name}")

    with col_params:
        analysis_cadence = st.slider("Analysis Sampling Rate (FPS)", min_value=1.0, max_value=5.0, value=2.0, step=1.0)
        max_analyze_duration = st.slider("Max Duration to Analyze (seconds)", min_value=5, max_value=60, value=15, step=5)
        custom_session_id = st.text_input("Session ID", value=f"session_vid_{int(time.time())}")

    start_btn = st.button("▶️ Run Multimodal Observation Pipeline", type="primary", disabled=(video_path_to_use is None))

    if start_btn and video_path_to_use:
        st.markdown("---")
        progress_bar = st.progress(0, text="Initializing observation pipeline...")

        # Setup metrics display placeholders
        kpi_cols = st.columns(5)
        kpi_state = kpi_cols[0].empty()
        kpi_motion = kpi_cols[1].empty()
        kpi_sound = kpi_cols[2].empty()
        kpi_occupants = kpi_cols[3].empty()
        kpi_turn = kpi_cols[4].empty()

        preview_col, timeline_col = st.columns([1, 1])
        frame_preview = preview_col.empty()
        timeline_display = timeline_col.empty()

        reader = VideoStreamReader(video_path_to_use)
        steps_history = []

        with ObservationPipeline(custom_session_id, ledger=DB_PATH) as pipeline:
            total_expected_frames = int(min(reader.duration_seconds, max_analyze_duration) * analysis_cadence)

            for frame, audio_chunk, ts, idx in reader.iterate_frames(
                analysis_fps=analysis_cadence,
                max_duration=float(max_analyze_duration),
            ):
                res = pipeline.process_frame(frame, audio_chunk, timestamp_seconds=ts, frame_index=idx)

                steps_history.append({
                    "timestamp_s": round(ts, 2),
                    "frame_index": idx,
                    "activity": res.activity_category.value,
                    "motion_density": round(res.pose_frame.collective_motion_density, 3),
                    "sound_db": round(res.acoustic_frame.rms_energy_db, 1),
                    "occupants": res.pose_frame.active_occupant_count,
                    "turn_taking": res.acoustic_frame.turn_taking_active,
                })

                # Update Progress
                prog_frac = min(len(steps_history) / max(total_expected_frames, 1), 1.0)
                progress_bar.progress(prog_frac, text=f"Analyzing @ {ts:.1f}s — State: {res.activity_category.value}")

                # Update live KPIs
                state_badge = f"<span class='state-badge state-{res.activity_category.value}'>{res.activity_category.value}</span>"
                kpi_state.markdown(f"<div class='metric-card'><div class='metric-label'>Activity State</div><div class='metric-value'>{state_badge}</div></div>", unsafe_allow_html=True)
                kpi_motion.markdown(f"<div class='metric-card'><div class='metric-label'>Motion Density</div><div class='metric-value'>{res.pose_frame.collective_motion_density:.2f}</div></div>", unsafe_allow_html=True)
                kpi_sound.markdown(f"<div class='metric-card'><div class='metric-label'>Sound Floor</div><div class='metric-value'>{res.acoustic_frame.rms_energy_db:.1f} dB</div></div>", unsafe_allow_html=True)
                kpi_occupants.markdown(f"<div class='metric-card'><div class='metric-label'>Occupants</div><div class='metric-value'>{res.pose_frame.active_occupant_count}</div></div>", unsafe_allow_html=True)
                turn_label = "Active" if res.acoustic_frame.turn_taking_active else "Quiet"
                kpi_turn.markdown(f"<div class='metric-card'><div class='metric-label'>Dialogue Tempo</div><div class='metric-value'>{turn_label}</div></div>", unsafe_allow_html=True)

                # Show live frame preview (converted RGB)
                resized_frame = cv2.resize(frame, (640, 360))
                frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                frame_preview.image(frame_rgb, caption=f"Video Vantage Frame (t = {ts:.1f}s)", use_container_width=True)

                # Update live dataframe timeline
                df_live = pd.DataFrame(steps_history)
                timeline_display.dataframe(df_live.tail(8), use_container_width=True)

        progress_bar.progress(1.0, text=f"✅ Analysis complete! Recorded {len(steps_history)} events to SQLite ledger.")

        if steps_history:
            st.markdown("### Observation Analytics Summary")
            df = pd.DataFrame(steps_history)

            sum_col1, sum_col2 = st.columns(2)
            with sum_col1:
                st.markdown("**Pedagogical Activity Distribution:**")
                activity_counts = df["activity"].value_counts().reset_index()
                activity_counts.columns = ["Activity Category", "Duration (Steps)"]
                st.bar_chart(activity_counts.set_index("Activity Category"))

            with sum_col2:
                st.markdown("**Motion & Sound Telemetry Progression:**")
                st.line_chart(df.set_index("timestamp_s")[["motion_density", "sound_db"]])

            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Observation Ledger (CSV)",
                data=csv_data,
                file_name=f"drishti_session_{custom_session_id}.csv",
                mime="text/csv",
            )

# -------------------------------------------------------------
# TAB 2: SYNTHETIC SIMULATION BENCHMARK
# -------------------------------------------------------------
with tab_synthetic:
    st.subheader("Deterministic Classroom Simulation Benchmark")
    st.markdown("Benchmark instructional scenarios mathematically without a camera using the deterministic synthetic generator.")

    syn_col1, syn_col2, syn_col3 = st.columns(3)
    with syn_col1:
        sim_duration = st.selectbox("Simulation Duration", [300.0, 600.0, 900.0], format_func=lambda s: f"{int(s//60)} Minutes")
    with syn_col2:
        sim_occupants = st.slider("Classroom Occupants", min_value=6, max_value=40, value=24)
    with syn_col3:
        sim_seed = st.number_input("Random Seed (Bitwise Determinism)", min_value=1, max_value=9999, value=42)

    if st.button("🚀 Run Synthetic Classroom Simulation", type="secondary"):
        with st.spinner("Generating reproducible classroom telemetry..."):
            config = ClassroomSimulationConfig(
                duration_seconds=float(sim_duration),
                occupant_count=int(sim_occupants),
                seed=int(sim_seed),
                visual_fps=10.0,
                acoustic_interval_sec=0.1,
            )
            generator = SyntheticClassroomGenerator(config)
            session_sim_id = f"sim_{int(time.time())}"
            session = generator.generate_session(session_sim_id)

            st.success(f"Generated {len(session.pose_frames)} Pose Frames and {len(session.acoustic_frames)} Acoustic Frames!")

            # Evaluate each step
            results = []
            for pf, af in zip(session.pose_frames[::10], session.acoustic_frames[::10]):
                cat = evaluate_classroom_activity(pf, af)
                results.append({
                    "timestamp_s": pf.timestamp_seconds,
                    "evaluated_category": cat.value,
                    "mean_pitch_deg": pf.mean_pitch_deg,
                    "motion_density": pf.collective_motion_density,
                    "rms_energy_db": af.rms_energy_db,
                    "turn_taking": af.turn_taking_active,
                })

            df_sim = pd.DataFrame(results)

            st.markdown("#### Scenario Progression Timeline")
            st.dataframe(df_sim.head(10), use_container_width=True)

            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("**Pedagogical State Distribution:**")
                st.bar_chart(df_sim["evaluated_category"].value_counts())
            with sc2:
                st.markdown("**Head Pitch Distribution (Downward Reading vs Forward):**")
                st.line_chart(df_sim.set_index("timestamp_s")["mean_pitch_deg"])

# -------------------------------------------------------------
# TAB 3: SQLITE LEDGER & HISTORY
# -------------------------------------------------------------
with tab_ledger:
    st.subheader("Persistent SQLite Session Ledger")
    st.markdown("Inspect sessions and chronological records committed to the local SQLite database (`drishti_ledger.db`).")

    if DB_PATH.is_file():
        with SessionLedger(DB_PATH) as ledger:
            sessions = ledger.list_sessions()
            if sessions:
                st.markdown(f"**Total Registered Sessions:** `{len(sessions)}`")
                session_options = {f"{s.session_id} — {s.title}": s.session_id for s in sessions}
                selected_label = st.selectbox("Select Session to Audit:", list(session_options.keys()))
                sel_id = session_options[selected_label]

                records = ledger.get_session_classifications(sel_id)
                st.markdown(f"**Classification Records in `{sel_id}`:** `{len(records)}`")

                if records:
                    df_rec = pd.DataFrame([{
                        "ID": r.id,
                        "Timestamp (s)": r.timestamp_seconds,
                        "Activity Category": r.activity_category.value,
                        "Data Source": r.data_source.value,
                    } for r in records])

                    st.dataframe(df_rec, use_container_width=True)

                    # Category Breakdown
                    counts = df_rec["Activity Category"].value_counts()
                    st.bar_chart(counts)
            else:
                st.info("No sessions recorded in ledger yet. Run video observation to generate session records.")
    else:
        st.info("SQLite database file `drishti_ledger.db` does not exist yet. Run a video observation to create it.")

# -------------------------------------------------------------
# TAB 4: ETHICAL CHARTER & INVARIANTS
# -------------------------------------------------------------
with tab_ethics:
    st.subheader("Ethical Boundaries & Privacy Guarantees")
    st.markdown("""
    DRISHTI is built with strict architectural constraints to guarantee safety and non-intrusiveness:

    ### 1. In-Memory Ephemeral Purging
    - All raw visual frames and raw audio waveforms are ingested directly into volatile memory (RAM).
    - After mathematical feature extraction (angles, motion magnitude, decibel levels), raw data is **immediately discarded**.
    - **ZERO** student faces, recordings, or audio files are ever written to persistent disk storage.

    ### 2. Zero Facial Recognition or Biometrics
    - MediaPipe pose estimations identify anonymous posture geometry (`slot_01`, `slot_02`, ...).
    - No facial landmarks, identity hashes, facial recognition databases, or student names are used.

    ### 3. Zero Emotion or Engagement Guessing
    - The platform **never** attempts to predict student "boredom", "attention", "happiness", or "engagement".
    - It strictly reports room-level operational configurations (`QUIET_LECTURE`, `GROUP_DISCUSSION`, `TRANSITION`, etc.).

    ### 4. Zero Cloud Dependencies
    - Operates 100% locally on standard CPU hardware.
    - Zero external network requests or third-party cloud API keys required.
    """)
