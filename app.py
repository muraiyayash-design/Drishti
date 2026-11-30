"""
DRISHTI (दृष्टि) — Multimodal Classroom Intelligence.
ZERO SYNTAX — Editorial Platform & Live Observation Lab.

Integrates:
1. Editorial Landing Page Showcase (Full Newsreader typography, 3D interactive carousel)
2. Live Multimodal Observation Engine (OpenCV + MediaPipe + Librosa + SQLite)
3. Deterministic Synthetic Simulation Benchmarks
4. Persistent SQLite Session Audits
"""

import os
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from drishti.core.synthetic import ClassroomSimulationConfig, SyntheticClassroomGenerator
from drishti.core.types import DataSource
from drishti.engine.rules import ActivityCategory, evaluate_classroom_activity
from drishti.pipeline.pipeline import ObservationPipeline
from drishti.storage.ledger import SessionLedger
from drishti.video.ingest import VideoStreamReader

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="DRISHTI (दृष्टि) — Multimodal Classroom Intelligence",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Bespoke Editorial Styling matching ZERO SYNTAX design tokens
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap');

    /* Global canvas */
    .stApp {
        background-color: #171717 !important;
        color: #E9E3D7 !important;
        font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Top header editorial typography */
    h1, h2, h3 {
        font-family: 'Newsreader', Georgia, serif !important;
        color: #E9E3D7 !important;
        font-weight: 500 !important;
        letter-spacing: -0.01em !important;
    }
    
    p, span, label, div {
        color: #C4B9A5;
    }
    
    /* Carbonized metric tiles */
    .metric-card {
        background-color: #1f1f1f;
        border: 1px solid #2d2d2d;
        border-radius: 6px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #9B958A;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .metric-value {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.9rem;
        font-weight: 500;
        color: #E9E3D7;
        margin-top: 4px;
    }
    
    /* State badges */
    .state-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
    }
    .state-QUIET_LECTURE { background-color: #1e293b; color: #93c5fd; border: 1px solid #3b82f6; }
    .state-GROUP_DISCUSSION { background-color: #064e3b; color: #86efac; border: 1px solid #10b981; }
    .state-INDIVIDUAL_WORK { background-color: #3b0764; color: #d8b4fe; border: 1px solid #a855f7; }
    .state-TEACHER_LED_EXPLANATION { background-color: #451a03; color: #fde047; border: 1px solid #f59e0b; }
    .state-TRANSITION { background-color: #450a0a; color: #fca5a5; border: 1px solid #ef4444; }
    .state-UNCERTAIN { background-color: #27272a; color: #d4d4d8; border: 1px solid #71717a; }

    /* Buttons in archival red */
    div.stButton > button {
        background-color: #8C302B !important;
        color: #E9E3D7 !important;
        border: none !important;
        border-radius: 4px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 500 !important;
        padding: 0.5rem 1.25rem !important;
        letter-spacing: 0.02em !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background-color: #a83d37 !important;
        box-shadow: 0 0 15px rgba(140, 48, 43, 0.4) !important;
    }

    /* Tabs navigation */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid #2d2d2d;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #9B958A;
        padding: 10px 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #E9E3D7 !important;
        border-bottom: 2px solid #8C302B !important;
    }
</style>
""", unsafe_allow_html=True)

DB_PATH = Path("drishti_ledger.db")
SAMPLE_VIDEO_PATH = Path("sample_data/classroom_multimodal.mp4")
INLINE_HTML_PATH = Path("index_inline.html")
STANDARD_HTML_PATH = Path("index.html")

# Top Navigation Bar
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    st.markdown("""
    <div style="display: flex; align-items: baseline; gap: 14px; margin-bottom: 8px;">
        <span style="font-family: 'Newsreader', Georgia, serif; font-size: 2.2rem; font-weight: 600; color: #E9E3D7;">DRISHTI</span>
        <span style="font-family: 'Newsreader', Georgia, serif; font-size: 1.5rem; color: #8C302B;">(दृष्टि)</span>
        <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: #9B958A; letter-spacing: 0.1em; text-transform: uppercase;">Multimodal Classroom Intelligence · ZERO SYNTAX</span>
    </div>
    """, unsafe_allow_html=True)

with top_col2:
    view_mode = st.radio(
        "Navigation Mode:",
        ["🏛️ Product Showcase", "🔬 Live Observation Lab"],
        horizontal=True,
        label_visibility="collapsed",
    )

# ==============================================================================
# MODE 1: EDITORIAL PRODUCT SHOWCASE (Original Bespoke Landing Page)
# ==============================================================================
if view_mode == "🏛️ Product Showcase":
    # Render the full editorial landing page with 3D carousel and typography
    if INLINE_HTML_PATH.is_file():
        html_content = INLINE_HTML_PATH.read_text(encoding="utf-8")
        components.html(html_content, height=1350, scrolling=True)
    elif STANDARD_HTML_PATH.is_file():
        html_content = STANDARD_HTML_PATH.read_text(encoding="utf-8")
        components.html(html_content, height=1350, scrolling=True)
    else:
        st.warning("Landing page template not found.")

# ==============================================================================
# MODE 2: LIVE MULTIMODAL OBSERVATION LAB
# ==============================================================================
else:
    tab_video, tab_synthetic, tab_ledger, tab_ethics = st.tabs([
        "🎥 Video File Observation",
        "🧪 Synthetic Simulation Benchmark",
        "📜 Persistent Session Ledger",
        "🛡️ Ethical Charter & Invariants",
    ])

    # -------------------------------------------------------------
    # TAB 1: VIDEO OBSERVATION
    # -------------------------------------------------------------
    with tab_video:
        st.markdown("### Classroom Video Analysis Pipeline")
        st.caption("Synchronous visual optical flow, head posture kinematics, and acoustic cadence feature extraction in RAM.")

        col_input, col_params = st.columns([2, 1])

        with col_input:
            video_source_mode = st.radio(
                "Select Video Source:",
                ["Use Built-in Classroom Test Video (Intel IoT DevKit)", "Upload Custom Video (.mp4, .mov, .avi)"],
                horizontal=True,
            )

            video_path_to_use = None
            if video_source_mode == "Use Built-in Classroom Test Video (Intel IoT DevKit)":
                if SAMPLE_VIDEO_PATH.is_file():
                    video_path_to_use = SAMPLE_VIDEO_PATH
                    st.info(f"Loaded: `{SAMPLE_VIDEO_PATH}` (1080p, 30 FPS, 32.8s)")
                else:
                    st.warning("Sample video file missing from `sample_data/`.")
            else:
                uploaded_file = st.file_uploader("Upload Classroom Video File", type=["mp4", "mov", "avi"])
                if uploaded_file is not None:
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    tfile.write(uploaded_file.read())
                    video_path_to_use = Path(tfile.name)
                    st.success(f"Uploaded: {uploaded_file.name}")

        with col_params:
            analysis_cadence = st.slider("Analysis Cadence (FPS)", min_value=1.0, max_value=5.0, value=2.0, step=1.0)
            max_analyze_duration = st.slider("Duration to Process (seconds)", min_value=5, max_value=60, value=15, step=5)
            custom_session_id = st.text_input("Session ID", value=f"session_vid_{int(time.time())}")

        start_btn = st.button("▶️ Launch Multimodal Observation", disabled=(video_path_to_use is None))

        if start_btn and video_path_to_use:
            st.markdown("---")
            progress_bar = st.progress(0, text="Initializing observation pipeline...")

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

                    prog_frac = min(len(steps_history) / max(total_expected_frames, 1), 1.0)
                    progress_bar.progress(prog_frac, text=f"Analyzing @ {ts:.1f}s — State: {res.activity_category.value}")

                    state_badge = f"<span class='state-badge state-{res.activity_category.value}'>{res.activity_category.value}</span>"
                    kpi_state.markdown(f"<div class='metric-card'><div class='metric-label'>Activity State</div><div class='metric-value'>{state_badge}</div></div>", unsafe_allow_html=True)
                    kpi_motion.markdown(f"<div class='metric-card'><div class='metric-label'>Motion Density</div><div class='metric-value'>{res.pose_frame.collective_motion_density:.2f}</div></div>", unsafe_allow_html=True)
                    kpi_sound.markdown(f"<div class='metric-card'><div class='metric-label'>Sound Floor</div><div class='metric-value'>{res.acoustic_frame.rms_energy_db:.1f} dB</div></div>", unsafe_allow_html=True)
                    kpi_occupants.markdown(f"<div class='metric-card'><div class='metric-label'>Occupants</div><div class='metric-value'>{res.pose_frame.active_occupant_count}</div></div>", unsafe_allow_html=True)
                    turn_label = "Active" if res.acoustic_frame.turn_taking_active else "Quiet"
                    kpi_turn.markdown(f"<div class='metric-card'><div class='metric-label'>Dialogue Tempo</div><div class='metric-value'>{turn_label}</div></div>", unsafe_allow_html=True)

                    resized_frame = cv2.resize(frame, (640, 360))
                    frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                    frame_preview.image(frame_rgb, caption=f"Video Vantage Frame (t = {ts:.1f}s)", use_container_width=True)

                    df_live = pd.DataFrame(steps_history)
                    timeline_display.dataframe(df_live.tail(8), use_container_width=True)

            progress_bar.progress(1.0, text=f"✅ Analysis complete! Recorded {len(steps_history)} events to SQLite ledger.")

            if steps_history:
                st.markdown("### Pedagogical Analytics Summary")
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
    # TAB 2: SYNTHETIC SIMULATION
    # -------------------------------------------------------------
    with tab_synthetic:
        st.markdown("### Deterministic Simulation Benchmark")
        st.caption("Benchmark instructional transitions mathematically without physical hardware using the synthetic generator.")

        syn_col1, syn_col2, syn_col3 = st.columns(3)
        with syn_col1:
            sim_duration = st.selectbox("Simulation Duration", [300.0, 600.0, 900.0], format_func=lambda s: f"{int(s//60)} Minutes")
        with syn_col2:
            sim_occupants = st.slider("Classroom Occupants", min_value=6, max_value=40, value=24)
        with syn_col3:
            sim_seed = st.number_input("Random Seed (Reproducible)", min_value=1, max_value=9999, value=42)

        if st.button("🚀 Run Synthetic Classroom Simulation"):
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
                    st.markdown("**Head Pitch Distribution (Downward Reading vs Upright):**")
                    st.line_chart(df_sim.set_index("timestamp_s")["mean_pitch_deg"])

    # -------------------------------------------------------------
    # TAB 3: SQLITE LEDGER & HISTORY
    # -------------------------------------------------------------
    with tab_ledger:
        st.markdown("### Persistent SQLite Session Ledger")
        st.caption("Inspect recorded sessions and chronological records committed to `drishti_ledger.db`.")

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

                        counts = df_rec["Activity Category"].value_counts()
                        st.bar_chart(counts)
                else:
                    st.info("No sessions recorded in ledger yet. Run video observation to generate records.")
        else:
            st.info("Database file `drishti_ledger.db` not yet created. Run a video observation to initialize.")

    # -------------------------------------------------------------
    # TAB 4: ETHICAL INVARIANTS
    # -------------------------------------------------------------
    with tab_ethics:
        st.markdown("### Ethical Boundaries & Privacy Guarantees")
        st.markdown("""
        DRISHTI is built with strict architectural constraints to guarantee student dignity and institutional safety:

        1. **In-Memory Ephemeral Purging**:
           - Visual frames and audio buffers are processed in volatile memory (RAM) and **immediately deleted**.
           - ZERO faces, audio recordings, or video files are written to disk.

        2. **Zero Facial Recognition or Biometrics**:
           - Occupants are represented as anonymous slots (`slot_01`, `slot_02`, ...).
           - No facial identification, student names, or emotion detection.

        3. **Deterministic Pedagogical Evaluation**:
           - The platform reports room-level operational states (`QUIET_LECTURE`, `GROUP_DISCUSSION`, etc.) with transparent boolean rules.
           - Rejects pseudo-scientific "boredom" or "attention" scoring.

        4. **Zero Cloud Dependencies**:
           - 100% local CPU processing with zero external API calls or subscription fees.
        """)
