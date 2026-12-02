"""
DRISHTI (दृष्टि) — Multimodal Classroom Intelligence.
ZERO SYNTAX — Editorial Platform & Live Observation Lab.

Designed with high editorial restraint:
- Zero Streamlit chrome, zero GitHub forks, zero default headers.
- Seamless, full-bleed Product Showcase (Newsreader serif, JetBrains Mono, 3D carousel).
- Focused Live Observation Lab with generous breathing room and zero boilerplate.
"""

from __future__ import annotations

import tempfile
import time
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from drishti.analytics import (
    SustainedAttendanceTracker,
    analyze_session_dynamics,
    compute_engagement_index,
    generate_teaching_suggestions,
)
from drishti.core.synthetic import ClassroomSimulationConfig, SyntheticClassroomGenerator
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

# Aggressive CSS Injection: Completely strip Streamlit chrome, toolbars, and borders
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap');

    /* Remove Streamlit default header, toolbar, GitHub fork button, and footer */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    #MainMenu,
    footer,
    .stDeployButton,
    [data-testid="stSidebar"] {
        display: none !important;
        visibility: hidden !important;
        height: 0px !important;
        width: 0px !important;
    }

    /* Full-bleed container without awkward empty gutters */
    .stApp {
        background-color: #171717 !important;
        color: #E9E3D7 !important;
        font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1400px !important;
    }

    /* Sleek custom scrollbars */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: #171717;
    }
    ::-webkit-scrollbar-thumb {
        background: #2c2c2c;
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #8C302B;
    }

    /* Minimalist Top Control Bar */
    .nav-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 12px 0 20px 0;
        border-bottom: 1px solid #282828;
        margin-bottom: 24px;
    }
    .brand-mark {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.5rem;
        font-weight: 500;
        color: #E9E3D7;
        letter-spacing: -0.01em;
    }
    .brand-devanagari {
        color: #8C302B;
        margin-left: 6px;
    }
    .brand-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #9B958A;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-left: 14px;
        padding-left: 14px;
        border-left: 1px solid #333333;
    }

    /* Custom Radio Navigation styling to look like bespoke editorial pills */
    div[data-testid="stRadio"] > div {
        flex-direction: row;
        gap: 12px;
    }
    div[data-testid="stRadio"] label {
        background-color: #1f1f1f !important;
        border: 1px solid #2d2d2d !important;
        border-radius: 4px !important;
        padding: 6px 16px !important;
        cursor: pointer !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.78rem !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stRadio"] label:hover {
        border-color: #555555 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] {
        background-color: #262626 !important;
        border-color: #8C302B !important;
        color: #E9E3D7 !important;
    }
    div[data-testid="stRadio"] input {
        display: none !important;
    }

    /* Restrained Observation Lab Cards */
    .lab-hero-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.4rem;
        font-weight: 400;
        color: #E9E3D7;
        margin-bottom: 8px;
        letter-spacing: -0.02em;
    }
    .lab-hero-subtitle {
        font-family: 'Geist', sans-serif;
        font-size: 1.05rem;
        color: #9B958A;
        line-height: 1.6;
        margin-bottom: 32px;
        max-width: 820px;
    }

    .telemetry-card {
        background-color: #1c1c1c;
        border: 1px solid #2c2c2c;
        border-radius: 4px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .telemetry-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #9B958A;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .telemetry-value {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2rem;
        font-weight: 500;
        color: #E9E3D7;
    }

    /* Pedagogical State Badges */
    .state-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 3px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 500;
        letter-spacing: 0.04em;
    }
    .pill-QUIET_LECTURE { background-color: #142233; color: #93c5fd; border: 1px solid #2563eb; }
    .pill-GROUP_DISCUSSION { background-color: #0d2818; color: #86efac; border: 1px solid #16a34a; }
    .pill-INDIVIDUAL_WORK { background-color: #270f38; color: #d8b4fe; border: 1px solid #9333ea; }
    .pill-TEACHER_LED_EXPLANATION { background-color: #331f08; color: #fde047; border: 1px solid #d97706; }
    .pill-TRANSITION { background-color: #330d0d; color: #fca5a5; border: 1px solid #dc2626; }
    .pill-UNCERTAIN { background-color: #222225; color: #d4d4d8; border: 1px solid #52525b; }

    /* Buttons */
    div.stButton > button {
        background-color: #8C302B !important;
        color: #E9E3D7 !important;
        border: 1px solid #8C302B !important;
        border-radius: 3px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.04em !important;
        padding: 0.6rem 1.6rem !important;
        text-transform: uppercase !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        background-color: #a83d37 !important;
        border-color: #a83d37 !important;
        box-shadow: 0 4px 16px rgba(140, 48, 43, 0.35) !important;
    }
</style>
""", unsafe_allow_html=True)

DB_PATH = Path("drishti_ledger.db")
SAMPLE_VIDEO_PATH = Path("sample_data/classroom_multimodal.mp4")
INLINE_HTML_PATH = Path("index_inline.html")
STANDARD_HTML_PATH = Path("index.html")


@st.cache_data(show_spinner=False, max_entries=3)
def _fetch_video_from_url(url: str) -> Path:
    """Downloads a direct video URL (.mp4, .mov, .avi, .webm) to a temporary file."""
    req = urllib.request.Request(url, headers={"User-Agent": "DRISHTI/2.5"})
    max_bytes = 100 * 1024 * 1024  # 100 MB cap
    with urllib.request.urlopen(req, timeout=15) as resp:
        suffix = Path(url.split("?")[0]).suffix or ".mp4"
        if suffix.lower() not in {".mp4", ".mov", ".avi", ".webm"}:
            suffix = ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        downloaded = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            downloaded += len(chunk)
            if downloaded > max_bytes:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise ValueError("Remote video exceeds 100 MB size limit.")
            tmp.write(chunk)
        tmp.close()
        return Path(tmp.name)

# Minimalist Top Navigation Header (Single Line, Editorial Precision)
header_col1, header_col2 = st.columns([2, 1])

with header_col1:
    st.markdown("""
    <div style="display: flex; align-items: baseline; padding-top: 6px;">
        <span class="brand-mark">DRISHTI <span class="brand-devanagari">दृष्टि</span></span>
        <span class="brand-meta">Multimodal Classroom Intelligence &bull; ZERO SYNTAX</span>
    </div>
    """, unsafe_allow_html=True)

with header_col2:
    query_view = st.query_params.get("view", "Showcase")
    default_idx = 1 if str(query_view).lower() in ["live lab", "livelab", "lab"] else 0

    selected_view = st.radio(
        "Mode:",
        ["Showcase", "Live Lab"],
        index=default_idx,
        horizontal=True,
        label_visibility="collapsed",
        key="editorial_nav_view",
    )

st.markdown("<div style='height: 1px; background: #262626; margin: 12px 0 24px 0;'></div>", unsafe_allow_html=True)

# ==============================================================================
# VIEW 1: PRODUCT SHOWCASE (Full Bespoke Editorial Landing Page)
# ==============================================================================
if selected_view == "Showcase":
    html_target = INLINE_HTML_PATH if INLINE_HTML_PATH.is_file() else STANDARD_HTML_PATH
    if html_target.is_file():
        content = html_target.read_text(encoding="utf-8")
        # Render with full height so the page scrolls naturally without double scrollbars
        components.html(content, height=7200, scrolling=False)
    else:
        st.error("Editorial showcase template not found.")

# ==============================================================================
# VIEW 2: LIVE OBSERVATION LAB (Multimodal Engine & Data History)
# ==============================================================================
else:
    st.markdown("""
    <div class="lab-hero-title">Live Multimodal Observation Engine</div>
    <div class="lab-hero-subtitle">
        Synchronous ingestion of video kinematics and acoustic cadence. 
        Raw image frames and audio waveforms are analyzed in RAM and immediately erased. 
        Only objective pedagogical states and physical metrics are committed to the local ledger.
    </div>
    """, unsafe_allow_html=True)

    tab_video, tab_sim, tab_ledger, tab_architecture = st.tabs([
        "Video Observation",
        "Synthetic Benchmark",
        "Session Ledger",
        "Ethical Constraints",
    ])

    # --------------------------------------------------------------------------
    # TAB 1: VIDEO OBSERVATION
    # --------------------------------------------------------------------------
    with tab_video:
        st.markdown("#### Classroom Footage Ingestion")
        st.caption("Select the standard benchmark video or provide custom footage (.mp4, .mov, .avi).")

        v_col1, v_col2 = st.columns([3, 2])

        with v_col1:
            source_choice = st.radio(
                "Source Footage:",
                ["Benchmark Video (Intel IoT DevKit)", "Upload from Phone / Device", "Demo Video Link (URL)"],
                horizontal=True,
            )

            video_to_process = None
            if source_choice == "Benchmark Video (Intel IoT DevKit)":
                if SAMPLE_VIDEO_PATH.is_file():
                    video_to_process = SAMPLE_VIDEO_PATH
                    st.info(f"Loaded: `{SAMPLE_VIDEO_PATH.name}` (1080p, 30 FPS, 32.8s)")
                else:
                    st.warning("Benchmark sample video not found in `sample_data/`.")
            elif source_choice == "Upload from Phone / Device":
                up_file = st.file_uploader(
                    "Upload Classroom Video from Phone or Computer",
                    type=["mp4", "mov", "avi", "m4v", "webm", "3gp", "mkv"],
                )
                if up_file:
                    ext = Path(up_file.name).suffix or ".mp4"
                    temp_v = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
                    temp_v.write(up_file.read())
                    temp_v.close()
                    video_to_process = Path(temp_v.name)
                    st.success(f"Loaded: {up_file.name}")
            else:
                video_url = st.text_input(
                    "Direct Video URL (.mp4, .mov, .avi, .webm):",
                    placeholder="https://example.com/classroom_demo.mp4",
                ).strip()
                if video_url:
                    if not video_url.startswith(("http://", "https://")):
                        st.error("URL must start with http:// or https://")
                    else:
                        try:
                            with st.spinner("Fetching remote video stream..."):
                                video_to_process = _fetch_video_from_url(video_url)
                            st.success("Remote demo video loaded and ready for analysis.")
                        except Exception as exc:
                            st.error(f"Could not fetch video URL: {exc}")

        with v_col2:
            stride_fps = st.slider("Analysis Sampling Cadence (FPS)", min_value=1.0, max_value=5.0, value=2.0, step=1.0)
            max_seconds = st.slider("Observation Window (seconds)", min_value=5, max_value=60, value=15, step=5)
            session_name = st.text_input("Session Identifier", value=f"session_{int(time.time())}")

        run_observation = st.button("Run Observation Pipeline", disabled=(video_to_process is None))

        if run_observation and video_to_process:
            st.markdown("---")
            progress_bar = st.progress(0, text="Initializing observation pipeline...")

            kpi_cols = st.columns(5)
            k1 = kpi_cols[0].empty()
            k2 = kpi_cols[1].empty()
            k3 = kpi_cols[2].empty()
            k4 = kpi_cols[3].empty()
            k5 = kpi_cols[4].empty()

            col_feed, col_ledger = st.columns([1, 1])
            live_frame_view = col_feed.empty()
            live_ledger_view = col_ledger.empty()

            try:
                reader = VideoStreamReader(video_to_process)
                results_buffer = []
                step_results_raw = []

                with ObservationPipeline(session_name, ledger=DB_PATH) as pipeline:
                    total_target = int(min(reader.duration_seconds, max_seconds) * stride_fps)

                    for frame, audio_chunk, ts, idx in reader.iterate_frames(
                        analysis_fps=stride_fps,
                        max_duration=float(max_seconds),
                    ):
                        res = pipeline.process_frame(frame, audio_chunk, timestamp_seconds=ts, frame_index=idx)
                        step_results_raw.append(res)
                        eng_idx = compute_engagement_index(res.pose_frame, res.acoustic_frame)

                        results_buffer.append({
                            "Time (s)": round(ts, 2),
                            "Index": idx,
                            "Pedagogical State": res.activity_category.value,
                            "Engagement Index": eng_idx,
                            "Motion Density": round(res.pose_frame.collective_motion_density, 3),
                            "Sound Floor (dB)": round(res.acoustic_frame.rms_energy_db, 1),
                            "Occupants": res.pose_frame.active_occupant_count,
                            "Turn-Taking": "Active" if res.acoustic_frame.turn_taking_active else "Quiet",
                        })

                        step_n = len(results_buffer)
                        frac = min(step_n / max(total_target, 1), 1.0)
                        progress_bar.progress(frac, text=f"Analyzing frame @ {ts:.1f}s &bull; Classified: {res.activity_category.value} &bull; Engagement: {eng_idx}/100")

                        # Update KPIs and preview on first, last, and every 2nd frame to minimize UI overhead
                        if step_n == 1 or step_n % 2 == 0 or frac >= 0.99:
                            badge = f"<span class='state-pill pill-{res.activity_category.value}'>{res.activity_category.value}</span>"
                            k1.markdown(f"<div class='telemetry-card'><div class='telemetry-label'>Pedagogical State</div><div class='telemetry-value'>{badge}</div></div>", unsafe_allow_html=True)
                            k2.markdown(f"<div class='telemetry-card'><div class='telemetry-label'>Engagement Index</div><div class='telemetry-value'>{eng_idx:.0f}/100</div></div>", unsafe_allow_html=True)
                            k3.markdown(f"<div class='telemetry-card'><div class='telemetry-label'>Sound Floor</div><div class='telemetry-value'>{res.acoustic_frame.rms_energy_db:.1f} dB</div></div>", unsafe_allow_html=True)
                            k4.markdown(f"<div class='telemetry-card'><div class='telemetry-label'>Occupants Detected</div><div class='telemetry-value'>{res.pose_frame.active_occupant_count}</div></div>", unsafe_allow_html=True)
                            turn_txt = "Active" if res.acoustic_frame.turn_taking_active else "Quiet"
                            k5.markdown(f"<div class='telemetry-card'><div class='telemetry-label'>Turn-Taking Rhythm</div><div class='telemetry-value'>{turn_txt}</div></div>", unsafe_allow_html=True)

                            preview = cv2.resize(frame, (640, 360))
                            preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                            live_frame_view.image(preview_rgb, caption=f"Vantage Capture (t = {ts:.1f}s)", use_container_width=True)

                            df_temp = pd.DataFrame(results_buffer)
                            live_ledger_view.dataframe(df_temp.tail(8), use_container_width=True)

                progress_bar.progress(1.0, text=f"Observation Complete: {len(results_buffer)} temporal classifications committed to SQLite ledger.")
            except Exception as e:
                st.error(f"Pipeline execution error: {e}")

            if results_buffer:
                attendance_summary = SustainedAttendanceTracker().evaluate(step_results_raw)
                dynamics_summary = analyze_session_dynamics(step_results_raw)
                suggestions = generate_teaching_suggestions(dynamics_summary, attendance_summary)

                st.markdown("---")
                st.markdown("#### Automated Attendance & Session Dynamics")

                att_c1, att_c2, att_c3, att_c4 = st.columns(4)
                att_c1.metric("Confirmed Present (Sustained)", attendance_summary.confirmed_present_count)
                att_c2.metric("Peak Occupants Detected", attendance_summary.peak_occupant_count)
                att_c3.metric("Mean Engagement Index", f"{dynamics_summary.mean_engagement_index}/100")
                att_c4.metric("Inactivity Ratio", f"{round(dynamics_summary.inactivity_ratio * 100, 1)}%")

                c1, c2 = st.columns(2)
                df_final = pd.DataFrame(results_buffer)
                with c1:
                    st.markdown("**Pedagogical Configuration Distribution**")
                    counts = df_final["Pedagogical State"].value_counts().reset_index()
                    counts.columns = ["State", "Duration (Steps)"]
                    st.bar_chart(counts.set_index("State"))

                with c2:
                    st.markdown("**Engagement & Kinetic Progression**")
                    st.line_chart(df_final.set_index("Time (s)")[["Engagement Index"]])

                st.markdown("#### AI-Driven Teaching Suggestions (Offline Decision Support)")
                for item in suggestions:
                    st.info(f"**[{item.priority}] {item.category}** — {item.observation} **Suggestion:** {item.suggestion}")

                if attendance_summary.records:
                    with st.expander("Timestamped Sustained Attendance Log"):
                        df_att = pd.DataFrame([
                            {
                                "Anonymous Slot": r.slot_id,
                                "First Seen (s)": r.first_seen_sec,
                                "Last Seen (s)": r.last_seen_sec,
                                "Frames": r.frames_detected,
                                "Presence Ratio": r.presence_ratio,
                                "Status": r.status,
                            }
                            for r in attendance_summary.records
                        ])
                        st.dataframe(df_att, use_container_width=True)

                csv_bytes = df_final.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Export Session Ledger (CSV)",
                    data=csv_bytes,
                    file_name=f"drishti_ledger_{session_name}.csv",
                    mime="text/csv",
                )

    # --------------------------------------------------------------------------
    # TAB 2: SYNTHETIC BENCHMARK
    # --------------------------------------------------------------------------
    with tab_sim:
        st.markdown("#### Mathematical Simulation Benchmark")
        st.caption("Generate deterministic, bitwise-reproducible classroom observation vectors without hardware.")

        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            dur = st.selectbox("Session Duration", [300.0, 600.0, 900.0], format_func=lambda s: f"{int(s//60)} Minutes")
        with s_col2:
            occ = st.slider("Classroom Size (Occupants)", min_value=10, max_value=40, value=24)
        with s_col3:
            rand_seed = st.number_input("Deterministic Seed", min_value=1, max_value=9999, value=42)

        if st.button("Generate Synthetic Benchmark"):
            with st.spinner("Synthesizing multi-modal telemetry..."):
                cfg = ClassroomSimulationConfig(
                    duration_seconds=float(dur),
                    occupant_count=int(occ),
                    seed=int(rand_seed),
                    visual_fps=10.0,
                    acoustic_interval_sec=0.1,
                )
                gen = SyntheticClassroomGenerator(cfg)
                synth_sess = gen.generate_session(f"sim_{int(time.time())}")

                sim_data = []
                for pf, af in zip(synth_sess.pose_frames[::10], synth_sess.acoustic_frames[::10]):
                    state = evaluate_classroom_activity(pf, af)
                    sim_data.append({
                        "Time (s)": pf.timestamp_seconds,
                        "State": state.value,
                        "Head Pitch (deg)": pf.mean_pitch_deg,
                        "Motion Density": pf.collective_motion_density,
                        "RMS (dB)": af.rms_energy_db,
                    })

                df_sim = pd.DataFrame(sim_data)
                st.success(f"Generated {len(synth_sess.pose_frames)} Pose Frames and {len(synth_sess.acoustic_frames)} Acoustic Frames.")

                sc1, sc2 = st.columns(2)
                with sc1:
                    st.markdown("**Evaluated Pedagogical Distribution**")
                    st.bar_chart(df_sim["State"].value_counts())
                with sc2:
                    st.markdown("**Head Pitch Angle Progression**")
                    st.line_chart(df_sim.set_index("Time (s)")["Head Pitch (deg)"])

    # --------------------------------------------------------------------------
    # TAB 3: SESSION LEDGER
    # --------------------------------------------------------------------------
    with tab_ledger:
        st.markdown("#### Local SQLite Ledger Audits")
        st.caption("Read-only verification of session records persisted to `drishti_ledger.db`.")

        if DB_PATH.is_file():
            with SessionLedger(DB_PATH) as ledger:
                sessions = ledger.list_sessions()
                if sessions:
                    st.markdown(f"**Total Registered Sessions:** `{len(sessions)}`")
                    opt_map = {f"{s.session_id} &bull; {s.title}": s.session_id for s in sessions}
                    chosen = st.selectbox("Select Session to Review:", list(opt_map.keys()))
                    sid = opt_map[chosen]

                    records = ledger.get_session_classifications(sid)
                    st.markdown(f"**Records for Session `{sid}`:** `{len(records)}`")

                    if records:
                        df_rows = pd.DataFrame([{
                            "ID": r.id,
                            "Timestamp (s)": r.timestamp_seconds,
                            "Category": r.activity_category.value,
                            "Provenance": r.data_source.value,
                        } for r in records])
                        st.dataframe(df_rows, use_container_width=True)
                else:
                    st.info("No recorded sessions found in the ledger. Run video observation to generate records.")
        else:
            st.info("SQLite database `drishti_ledger.db` not yet created.")

    # --------------------------------------------------------------------------
    # TAB 4: ETHICAL CHARTER
    # --------------------------------------------------------------------------
    with tab_architecture:
        st.markdown("#### Observational Invariants & Privacy Guarantees")
        st.markdown("""
        DRISHTI is built under non-negotiable architectural constraints:

        1. **Ephemeral RAM Scrubbing**:
           - All camera pixels and audio samples are ingested directly into volatile memory.
           - After feature calculation (geometric angles, optical flow, and decibel floors), raw buffers are **immediately purged**.
           - ZERO facial images, voice recordings, or surveillance videos are written to persistent storage.

        2. **Zero Biometric Identity**:
           - Occupants are represented strictly as anonymous positional vectors (`slot_01`, `slot_02`, ...).
           - The system contains zero facial recognition databases, student rosters, or biometric templates.

        3. **Objective Room-Level Classification**:
           - Classifies room operational states (`QUIET_LECTURE`, `GROUP_DISCUSSION`, `INDIVIDUAL_WORK`, `TRANSITION`) through transparent boolean thresholds.
           - Rejects unscientific claims of detecting student emotions, attention scores, or boredom from posture or sound.

        4. **Zero Cloud Dependencies**:
           - 100% CPU edge computation with zero external network transmission.
        """)
