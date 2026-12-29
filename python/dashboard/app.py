"""CROWDVISION — CCTV Command Center Streamlit Dashboard.

Launch from the project root in Ubuntu WSL:
    source .venv/bin/activate
    streamlit run python/dashboard/app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.dashboard.data_loader import (  # noqa: E402
    build_combined_density_json,
    build_frame_results_csv,
    check_environment_status,
    execute_all_modes_comparison,
    execute_pipeline_mode,
    inspect_video_metadata,
    list_available_videos,
    load_dashboard_run_bundle,
    save_uploaded_video,
)
from python.dashboard.theme import (  # noqa: E402
    COMMAND_CENTER_CSS,
    LEVEL_COLORS,
    apply_plotly_dark_layout,
    render_kpi_card,
    render_mode_card,
    render_section_header,
    render_status_badge,
    render_top_bar,
)

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CROWDVISION — Crowd Density Command Center",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(COMMAND_CENTER_CSS, unsafe_allow_html=True)

NAV_TABS = [
    "Overview",
    "Video Analysis",
    "Performance Analytics",
    "Heatmaps",
    "Reports",
]

MODE_META = {
    "Sequential": {
        "icon": "⚙️",
        "tag": "SINGLE-THREADED BASELINE",
        "desc": "Runs extraction, YOLOv8n + ByteTrack, and density calculation sequentially on CPU.",
    },
    "OpenMP": {
        "icon": "🧵",
        "tag": "SHARED-MEMORY THREADS",
        "desc": "Processes frames concurrently across CPU threads inside one C++17 process.",
    },
    "MPI": {
        "icon": "🛰️",
        "tag": "DISTRIBUTED PROCESSES",
        "desc": "Uses OpenMPI rank 0 to distribute frames and gather ordered results across processes.",
    },
    "Hybrid MPI + OpenMP": {
        "icon": "⚡",
        "tag": "TWO-LEVEL PARALLEL",
        "desc": "Combines OpenMPI across ranks with OpenMP threads inside each rank.",
    },
}

PALETTE = {
    "Sequential": "#38bdf8",
    "OpenMP": "#22c55e",
    "MPI": "#a78bfa",
    "Hybrid": "#f97316",
}

defaults = {
    "active_page": "Overview",
    "proc_mode": "Hybrid MPI + OpenMP",
    "omp_threads": 4,
    "mpi_processes": 2,
    "extract_interval": 15,
    "conf_threshold": 0.40,
    "active_run_dir": None,
    "active_comparison": None,
    "last_status_label": "IDLE // READY",
    "last_status_color": "#38bdf8",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _navigate(target_tab: str) -> None:
    st.session_state["active_page"] = target_tab


def _get_current_bundle() -> Optional[Dict[str, object]]:
    """Return strictly the currently active/most recent dashboard run bundle."""
    run_dir_str = st.session_state.get("active_run_dir")
    if not run_dir_str:
        return None
    run_path = Path(run_dir_str)
    if not run_path.exists():
        return None
    return load_dashboard_run_bundle(run_path)


def _format_unique(value: Optional[int]) -> str:
    return str(value) if value is not None else "N/A"


def _render_people_metric_strip(bundle: Dict[str, object]) -> None:
    """Display strictly separated people-counting KPIs with clear definitions."""
    unique_val = bundle.get("unique_people_tracked")
    unique_str = _format_unique(unique_val)
    unique_sub = (
        f"Distinct IDs · {bundle.get('tracking_method', 'ByteTrack')}"
        if unique_val is not None
        else "Tracking unavailable"
    )
    status = str(bundle.get("overall_status", "N/A"))
    status_color = LEVEL_COLORS.get(status, "#94a3b8")
    t_str = f"{bundle['processing_time_ms']:.1f} ms" if bundle.get("processing_time_ms") is not None else "N/A"
    f_str = f"{bundle['processing_fps']:.2f} FPS" if bundle.get("processing_fps") is not None else "N/A"

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(render_kpi_card("Frames Analyzed", str(bundle["total_frames"]), str(bundle["mode"])), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Unique People Tracked", unique_str, unique_sub, "#22d3ee"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Avg People / Frame", f"{bundle['avg_people_per_frame']:.2f}", "Total dets ÷ frames"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("Peak Crowd Count", str(bundle["peak_crowd_count"]), "Max in a single frame", "#38bdf8"), unsafe_allow_html=True)
    k5.markdown(render_kpi_card("Crowd Status", status, f"Avg density {bundle['avg_density']:.2f}", status_color), unsafe_allow_html=True)
    k6.markdown(render_kpi_card("Processing Time", t_str, f_str), unsafe_allow_html=True)

    st.caption(
        f"📊 **Total Person Detections Across Frames:** `{bundle['total_person_detections']}` "
        "(sum of per-frame detections — the same person may appear in multiple frames and is NOT counted multiple times in **Unique People Tracked**)."
    )
    if bundle.get("unique_people_tracked") is None:
        st.caption("⚠️ Unique People Tracked is **N/A** because tracking was not available for this run.")
    elif bundle["total_person_detections"] == 0:
        st.caption(
            "⚠️ **0 people detected** — expected for `videos/synthetic_test.mp4` "
            "(moving geometric shapes, not real people)."
        )


def _render_live_comparison_charts(df: pd.DataFrame, video_name: str) -> None:
    c1, c2 = st.columns(2)
    with c1:
        fig_t = px.bar(df, x="mode", y="avg_time_ms", color="family", color_discrete_map=PALETTE)
        apply_plotly_dark_layout(fig_t, f"{video_name} — Execution Time (Lower = Faster)", "Processing Mode", "Wall Time (ms)")
        fig_t.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_t, width="stretch")
    with c2:
        fig_f = px.bar(df, x="mode", y="fps", color="family", color_discrete_map=PALETTE)
        apply_plotly_dark_layout(fig_f, f"{video_name} — Throughput (Higher = Faster)", "Processing Mode", "FPS")
        fig_f.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_f, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig_s = px.bar(df, x="mode", y="speedup", color="family", color_discrete_map=PALETTE)
        fig_s.add_hline(y=1.0, line_dash="dash", line_color="#94a3b8", annotation_text="Sequential (1.0×)")
        apply_plotly_dark_layout(fig_s, f"{video_name} — Speedup vs Sequential", "Processing Mode", "Speedup (×)")
        fig_s.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_s, width="stretch")
    with c4:
        fig_e = px.bar(df, x="mode", y="efficiency_percent", color="family", color_discrete_map=PALETTE)
        apply_plotly_dark_layout(fig_e, f"{video_name} — Parallel Efficiency (%)", "Processing Mode", "Efficiency (%)")
        fig_e.update_xaxes(tickangle=-20)
        st.plotly_chart(fig_e, width="stretch")


def _render_live_results_gallery(bundle: Dict[str, object], video_path: Optional[Path] = None) -> None:
    st.markdown(render_section_header("Live Video Analysis Results"), unsafe_allow_html=True)
    _render_people_metric_strip(bundle)

    if video_path and video_path.exists():
        st.markdown("#### Original Video")
        try:
            st.video(str(video_path))
        except Exception:
            st.caption("Browser preview unavailable for this codec.")

    st.markdown("#### Processed Frame Gallery (Detection Boxes, Density Grid & Heatmaps)")
    for item in bundle.get("frames", []):
        rep = item["report"]
        p_cnt = int(rep.get("total_people", 0))
        lvl = str(rep.get("overall_level", "Low"))
        tids = item.get("track_ids", [])
        tid_label = f" · Track IDs: {tids}" if tids else ""
        st.markdown(
            f'<div class="cv-card" style="padding:0.6rem 0.9rem;margin-bottom:0.4rem;">'
            f'<strong style="color:#f8fafc;">{html.escape(item["filename"])}</strong>'
            f' &nbsp;|&nbsp; People in Frame: <strong style="color:#22d3ee;">{p_cnt}</strong>'
            f' &nbsp;|&nbsp; Density: <strong>{rep.get("overall_density", 0.0):.2f}</strong>'
            f' &nbsp;|&nbsp; {render_status_badge(lvl)}'
            f'<span style="color:#64748b;font-size:0.78rem;">{html.escape(tid_label)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        g1, g2, g3 = st.columns(3)
        with g1:
            if item["detected_path"]:
                st.image(str(item["detected_path"]), caption="Person Detection & Tracking", width="stretch")
        with g2:
            if item["visualization_path"]:
                st.image(str(item["visualization_path"]), caption="Crowd Density Grid", width="stretch")
        with g3:
            if item["heatmap_path"]:
                st.image(str(item["heatmap_path"]), caption="Crowd Heatmap", width="stretch")


# ---------------------------------------------------------------------------
# Persistent Top Command Bar & Navigation (5 Clean Tabs)
# ---------------------------------------------------------------------------
env_status = check_environment_status()
all_ready = all(env_status.values())

st.markdown(
    render_top_bar(
        system_online=all_ready,
        proc_status_label=st.session_state["last_status_label"],
        proc_color=st.session_state["last_status_color"],
    ),
    unsafe_allow_html=True,
)

current_page = st.radio(
    "Primary Navigation",
    NAV_TABS,
    horizontal=True,
    key="active_page",
    label_visibility="collapsed",
)


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
def page_overview() -> None:
    col_title, col_cta = st.columns([4.2, 1.2])
    with col_title:
        st.markdown(
            render_section_header(
                "Operations Overview",
                "Accurate live telemetry from your current video analysis session.",
            ),
            unsafe_allow_html=True,
        )
    with col_cta:
        st.button(
            "UPLOAD VIDEO",
            type="primary",
            width="stretch",
            on_click=_navigate,
            args=("Video Analysis",),
        )

    bundle = _get_current_bundle()
    if bundle is None or bundle["total_frames"] == 0:
        kcols = st.columns(6)
        for col, lbl in zip(
            kcols,
            [
                "Frames Analyzed",
                "Unique People Tracked",
                "Avg People / Frame",
                "Peak Crowd Count",
                "Crowd Status",
                "Processing Time",
            ],
        ):
            col.markdown(render_kpi_card(lbl, "—", "Awaiting analysis"), unsafe_allow_html=True)
        st.info(
            "No video analyzed in this session yet. Click **UPLOAD VIDEO** to analyze a video and view real-time metrics."
        )
        return

    st.caption(f"Current Video: **`{bundle['video_source']}`** · Mode: **{bundle['mode']}**")
    _render_people_metric_strip(bundle)

    frame_rows = [
        {
            "Frame": f["filename"],
            "People in Frame": int(f["report"].get("total_people", 0)),
            "Status": str(f["report"].get("overall_level", "Low")),
        }
        for f in bundle["frames"]
    ]
    df_frames = pd.DataFrame(frame_rows)

    c_left, c_right = st.columns([3, 2])
    with c_left:
        fig_p = px.bar(
            df_frames,
            x="Frame",
            y="People in Frame",
            color="Status",
            color_discrete_map=LEVEL_COLORS,
        )
        apply_plotly_dark_layout(fig_p, "People Visible per Analyzed Frame", "Frame", "People Count")
        st.plotly_chart(fig_p, width="stretch")

    with c_right:
        status_counts = df_frames["Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Frames"]
        fig_d = px.bar(
            status_counts,
            x="Status",
            y="Frames",
            color="Status",
            color_discrete_map=LEVEL_COLORS,
        )
        apply_plotly_dark_layout(fig_d, "Per-Frame Crowd Status Distribution", "Status Level", "Frames")
        st.plotly_chart(fig_d, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: VIDEO ANALYSIS
# ---------------------------------------------------------------------------
def page_video_analysis() -> None:
    st.markdown(
        render_section_header(
            "Video Analysis Console",
            "Upload footage, choose a processing mode beneath it, and run single-mode or live 4-mode comparison with ByteTrack person tracking.",
        ),
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Drag and drop a video file here (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
    )

    selected_video: Optional[Path] = None
    if uploaded is not None:
        token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("last_uploaded_token") != token:
            try:
                saved = save_uploaded_video(uploaded.name, uploaded.getvalue())
                st.session_state["last_uploaded_path"] = str(saved)
                st.session_state["last_uploaded_token"] = token
                st.success(f"Uploaded video saved to `{saved.relative_to(_PROJECT_ROOT)}`.")
            except Exception as exc:
                st.error(f"Failed to save uploaded video: {exc}")
                return
        selected_video = Path(st.session_state["last_uploaded_path"])
    else:
        available = list_available_videos()
        if available:
            labels = {str(p.relative_to(_PROJECT_ROOT)): p for p in available}
            pick = st.selectbox("Or select an existing video", list(labels.keys()))
            selected_video = labels[pick]
        else:
            st.info("Upload a video above (MP4, AVI, or MOV) to begin analysis.")
            return

    if selected_video is None or not selected_video.exists():
        st.error("Selected video file could not be found.")
        return

    meta, err = inspect_video_metadata(selected_video)
    if err or meta is None:
        st.error(err or "Could not decode video metadata.")
        return

    col_prev, col_meta = st.columns([3, 2])
    with col_prev:
        st.markdown('<div class="cv-card-title">Video Preview</div>', unsafe_allow_html=True)
        try:
            st.video(str(selected_video))
        except Exception:
            st.warning("Browser preview unavailable for this codec; OpenCV analysis is still supported.")

    with col_meta:
        st.markdown('<div class="cv-card-title">Stream Metadata</div>', unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.markdown(render_kpi_card("Resolution", f"{meta['width']} × {meta['height']}"), unsafe_allow_html=True)
        m2.markdown(render_kpi_card("Frame Rate", f"{meta['fps']} FPS"), unsafe_allow_html=True)
        m3, m4 = st.columns(2)
        m3.markdown(render_kpi_card("Total Frames", str(meta["total_frames"])), unsafe_allow_html=True)
        m4.markdown(render_kpi_card("Duration", f"{meta['duration_seconds']} s"), unsafe_allow_html=True)
        st.caption(f"Filename: `{selected_video.name}`")

        p1, p2 = st.columns(2)
        with p1:
            st.session_state["extract_interval"] = int(
                st.number_input(
                    "Frame Extraction Interval",
                    min_value=1,
                    max_value=300,
                    value=int(st.session_state["extract_interval"]),
                    step=1,
                )
            )
        with p2:
            st.session_state["conf_threshold"] = float(
                st.slider(
                    "YOLO Confidence",
                    min_value=0.10,
                    max_value=0.95,
                    value=float(st.session_state["conf_threshold"]),
                    step=0.05,
                )
            )

    if selected_video.name == "synthetic_test.mp4":
        st.caption("ℹ️ `synthetic_test.mp4` contains moving geometric shapes (no real people); `0` detections is expected.")

    # Processing Modes directly beneath upload & preview
    st.markdown("---")
    st.markdown(
        render_section_header(
            "Select Processing Mode",
            "Pick one mode for quick analysis, or run ALL 4 modes on this video using the exact same interval and confidence threshold.",
        ),
        unsafe_allow_html=True,
    )

    ready_map = {
        "Sequential": env_status["yolo_model"],
        "OpenMP": env_status["yolo_model"] and env_status["openmp_binary"],
        "MPI": env_status["yolo_model"] and env_status["mpi_binary"],
        "Hybrid MPI + OpenMP": env_status["yolo_model"] and env_status["hybrid_binary"],
    }

    mcols = st.columns(4)
    for col, mname in zip(mcols, MODE_META.keys()):
        m = MODE_META[mname]
        is_active = st.session_state["proc_mode"] == mname
        with col:
            st.markdown(
                render_mode_card(
                    icon=m["icon"],
                    name=mname,
                    tag=m["tag"],
                    description=m["desc"],
                    ready=ready_map[mname],
                    active=is_active,
                ),
                unsafe_allow_html=True,
            )
            if st.button(
                "ACTIVE" if is_active else f"Select {mname.split()[0]}",
                key=f"va_mode_{mname}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["proc_mode"] = mname
                st.rerun()

    mode = st.session_state["proc_mode"]
    wc1, wc2, wc3 = st.columns([1.4, 1.4, 1.8])
    with wc1:
        st.session_state["omp_threads"] = int(
            st.select_slider(
                "OpenMP Threads (OpenMP & Hybrid)",
                options=[1, 2, 4, 8],
                value=int(st.session_state["omp_threads"]),
            )
        )
    with wc2:
        st.session_state["mpi_processes"] = int(
            st.select_slider(
                "MPI Processes (MPI & Hybrid)",
                options=[1, 2, 4, 8],
                value=int(st.session_state["mpi_processes"]),
            )
        )
    with wc3:
        total_w = int(st.session_state["mpi_processes"]) * int(st.session_state["omp_threads"])
        if total_w > 8:
            st.warning(
                f"Hybrid total workers = **{total_w}** (exceeds **8 logical threads** on this machine)."
            )
        else:
            st.info(
                f"Active: **{mode}** · OpenMP `{st.session_state['omp_threads']}T` · "
                f"MPI `{st.session_state['mpi_processes']}P` · Hybrid `{st.session_state['mpi_processes']}P×{st.session_state['omp_threads']}T`"
            )

    a1, a2 = st.columns(2)
    with a1:
        start_single = st.button(f"START ANALYSIS ({mode.upper()})", type="primary", width="stretch")
    with a2:
        start_compare_all = st.button("RUN ALL 4 MODES & COMPARE", type="secondary", width="stretch")

    if start_single:
        prog = st.progress(0.0, text="Initializing analysis...")
        status_slot = st.empty()

        def _cb(pct: float, msg: str) -> None:
            prog.progress(min(1.0, max(0.0, pct)), text=msg)
            status_slot.info(msg)

        run_dir, summary, run_err = execute_pipeline_mode(
            video_path=selected_video,
            mode=mode,
            interval=int(st.session_state["extract_interval"]),
            confidence_threshold=float(st.session_state["conf_threshold"]),
            omp_threads=int(st.session_state["omp_threads"]),
            mpi_processes=int(st.session_state["mpi_processes"]),
            progress_cb=_cb,
        )
        if run_err or run_dir is None or summary is None:
            prog.empty()
            status_slot.empty()
            st.session_state["last_status_label"] = "ERROR"
            st.session_state["last_status_color"] = "#ef4444"
            st.error(run_err or "Analysis failed.")
            return

        st.session_state["active_run_dir"] = str(run_dir)
        st.session_state["last_status_label"] = f"OK · {summary.get('processing_mode', 'DONE')}"
        st.session_state["last_status_color"] = "#22c55e"
        status_slot.success(f"Completed **{summary.get('processing_mode')}** analysis with ByteTrack.")

        bundle = load_dashboard_run_bundle(run_dir)
        if bundle:
            _render_live_results_gallery(bundle, video_path=selected_video)

    if start_compare_all:
        prog = st.progress(0.0, text="Running all 4 modes on this video...")
        status_slot = st.empty()

        def _cb_all(pct: float, msg: str) -> None:
            prog.progress(min(1.0, max(0.0, pct)), text=msg)
            status_slot.info(msg)

        compare_dir, payload, cmp_err = execute_all_modes_comparison(
            video_path=selected_video,
            interval=int(st.session_state["extract_interval"]),
            confidence_threshold=float(st.session_state["conf_threshold"]),
            omp_threads=int(st.session_state["omp_threads"]),
            mpi_processes=int(st.session_state["mpi_processes"]),
            progress_cb=_cb_all,
        )
        if cmp_err or compare_dir is None or payload is None:
            prog.empty()
            status_slot.empty()
            st.session_state["last_status_label"] = "ERROR"
            st.session_state["last_status_color"] = "#ef4444"
            st.error(cmp_err or "4-mode comparison failed.")
            return

        st.session_state["active_comparison"] = payload
        if payload.get("primary_run_dir"):
            st.session_state["active_run_dir"] = str(payload["primary_run_dir"])
        st.session_state["last_status_label"] = "OK · ALL 4 MODES"
        st.session_state["last_status_color"] = "#22c55e"
        status_slot.success(
            f"All 4 modes completed on **{payload['video_source']}** ({payload['num_frames']} frames). "
            "Results are live here, in **Performance Analytics**, and in **Reports**."
        )

        df_cmp = pd.DataFrame(payload["rows"])
        st.markdown(render_section_header(f"Live 4-Mode Comparison — {payload['video_source']}"), unsafe_allow_html=True)
        _render_live_comparison_charts(df_cmp, payload["video_source"])
        st.dataframe(df_cmp, width="stretch", hide_index=True)

        if payload.get("primary_run_dir"):
            bundle = load_dashboard_run_bundle(Path(str(payload["primary_run_dir"])))
            if bundle:
                _render_live_results_gallery(bundle, video_path=selected_video)


# ---------------------------------------------------------------------------
# PAGE 3: PERFORMANCE ANALYTICS (LIVE COMPARISON ONLY!)
# ---------------------------------------------------------------------------
def page_performance_analytics() -> None:
    st.markdown(
        render_section_header(
            "Performance Analytics — Live Comparison",
            "End-to-end execution comparison strictly from the current video's 4-mode run.",
        ),
        unsafe_allow_html=True,
    )

    live_cmp = st.session_state.get("active_comparison")
    if not live_cmp or not live_cmp.get("rows"):
        st.info("No live comparison available. Upload a video and run all four processing modes.")
        return

    df_live = pd.DataFrame(live_cmp["rows"])
    fastest = df_live.loc[df_live["avg_time_ms"].idxmin()]
    seq_rows = df_live[df_live["family"] == "Sequential"]
    seq_time_str = f"{seq_rows.iloc[0]['avg_time_ms']:.1f} ms" if not seq_rows.empty else "N/A"
    seq_fps_str = f"{seq_rows.iloc[0]['fps']:.2f} FPS" if not seq_rows.empty else "N/A"

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.markdown(render_kpi_card("Video Analyzed", str(live_cmp.get("video_source", "—")), f"{live_cmp.get('num_frames', 0)} frames · conf≥{live_cmp.get('confidence_threshold', 0.40):.2f}"), unsafe_allow_html=True)
    sc2.markdown(render_kpi_card("Sequential Baseline", seq_time_str, seq_fps_str), unsafe_allow_html=True)
    sc3.markdown(render_kpi_card("Fastest Mode", str(fastest["mode"]), f"{fastest['avg_time_ms']:.1f} ms", "#22c55e"), unsafe_allow_html=True)
    sc4.markdown(render_kpi_card("Peak Speedup", f"{df_live['speedup'].max():.3f}×", "vs Sequential on this video", "#22d3ee"), unsafe_allow_html=True)

    _render_live_comparison_charts(df_live, str(live_cmp.get("video_source", "Current Video")))
    st.markdown("#### Worker Configuration & End-to-End Comparison Table")
    st.dataframe(
        df_live[
            [
                "mode",
                "mpi_processes",
                "omp_threads",
                "total_workers",
                "frames",
                "avg_time_ms",
                "fps",
                "speedup",
                "efficiency_percent",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "All timings above are real **end-to-end execution times** on the exact same video, interval, "
        "and confidence threshold. Compute-kernel profiles are never mixed in."
    )


# ---------------------------------------------------------------------------
# PAGE 4: HEATMAPS (Current run only!)
# ---------------------------------------------------------------------------
def page_heatmaps() -> None:
    st.markdown(
        render_section_header(
            "Crowd Heatmaps",
            "Inspect original video frames, detection boxes, density grid overlays, and Gaussian heatmaps from the current run.",
        ),
        unsafe_allow_html=True,
    )

    bundle = _get_current_bundle()
    if bundle is None or not bundle["frames"]:
        st.info("No analysis outputs in the current session yet. Upload and analyze a video on **Video Analysis**.")
        return

    frame_names = [f["filename"] for f in bundle["frames"]]
    chosen_name = st.selectbox("Inspect Frame", frame_names)
    selected = next(f for f in bundle["frames"] if f["filename"] == chosen_name)
    rep = selected["report"]
    people_cnt = int(rep.get("total_people", 0))
    overall_level = str(rep.get("overall_level", "Low"))

    st.markdown(
        f'<div class="cv-card" style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.75rem;">'
        f'  <div><strong style="color:#f8fafc;">{html.escape(selected["filename"])}</strong>'
        f'  <span style="color:#64748b;"> · {rep.get("image_width", "?")}×{rep.get("image_height", "?")} px</span></div>'
        f'  <div style="display:flex;align-items:center;gap:1rem;font-family:JetBrains Mono,monospace;font-size:0.82rem;">'
        f'    <span>People in Frame: <strong style="color:#22d3ee;">{people_cnt}</strong></span>'
        f'    <span>Density: <strong>{rep.get("overall_density", 0.0):.2f}</strong></span>'
        f'    {render_status_badge(overall_level)}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if people_cnt == 0:
        st.caption("ℹ️ Zero people detected in this frame — heatmap intentionally remains empty (no fabricated hotspots).")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="cv-card-title">Original Frame</div>', unsafe_allow_html=True)
        if selected["original_path"]:
            st.image(str(selected["original_path"]), width="stretch")
    with c2:
        st.markdown('<div class="cv-card-title">Crowd Density Grid</div>', unsafe_allow_html=True)
        if selected["visualization_path"]:
            st.image(str(selected["visualization_path"]), width="stretch")
    with c3:
        st.markdown('<div class="cv-card-title">Crowd Heatmap</div>', unsafe_allow_html=True)
        if selected["heatmap_path"]:
            st.image(str(selected["heatmap_path"]), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 5: REPORTS (CURRENT RUN ONLY — NO OLD BENCHMARKS!)
# ---------------------------------------------------------------------------
def page_reports() -> None:
    st.markdown(
        render_section_header(
            "Current Run Reports & Exports",
            "Download summaries, frame-level data, density reports, and the live 4-mode comparison for the current session.",
        ),
        unsafe_allow_html=True,
    )

    bundle = _get_current_bundle()
    live_cmp = st.session_state.get("active_comparison")

    if bundle is None and not live_cmp:
        st.info("No current run report available yet. Upload and analyze a video on **Video Analysis**.")
        return

    if bundle is not None:
        unique_str = _format_unique(bundle.get("unique_people_tracked"))
        t_str = f"{bundle['processing_time_ms']:.1f} ms" if bundle.get("processing_time_ms") is not None else "N/A"
        f_str = f"{bundle['processing_fps']:.2f} FPS" if bundle.get("processing_fps") is not None else "N/A"

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.markdown(render_kpi_card("Video Filename", str(bundle["video_source"])), unsafe_allow_html=True)
        r2.markdown(render_kpi_card("Processing Mode", str(bundle["mode"])), unsafe_allow_html=True)
        r3.markdown(render_kpi_card("Frames Analyzed", str(bundle["total_frames"])), unsafe_allow_html=True)
        r4.markdown(render_kpi_card("Unique Tracked", unique_str, "ByteTrack IDs", "#22d3ee"), unsafe_allow_html=True)
        r5.markdown(render_kpi_card("Avg People / Frame", f"{bundle['avg_people_per_frame']:.2f}"), unsafe_allow_html=True)

        r6, r7, r8, r9, r10 = st.columns(5)
        r6.markdown(render_kpi_card("Peak Crowd Count", str(bundle["peak_crowd_count"])), unsafe_allow_html=True)
        r7.markdown(render_kpi_card("Total Detections", str(bundle["total_person_detections"]), "Across all frames"), unsafe_allow_html=True)
        r8.markdown(render_kpi_card("Avg Density", f"{bundle['avg_density']:.2f}", str(bundle["overall_status"])), unsafe_allow_html=True)
        r9.markdown(render_kpi_card("Processing Time", t_str), unsafe_allow_html=True)
        r10.markdown(render_kpi_card("Throughput", f_str, accent="#38bdf8"), unsafe_allow_html=True)

        st.markdown("#### Download Current Run Files")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "Current Processing Summary JSON",
                data=json.dumps(bundle["summary_data"], indent=2),
                file_name=f"{Path(bundle['video_source']).stem}_summary.json",
                mime="application/json",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Current Frame-Level Results CSV",
                data=build_frame_results_csv(bundle),
                file_name=f"{Path(bundle['video_source']).stem}_frames.csv",
                mime="text/csv",
                width="stretch",
            )
        with d3:
            st.download_button(
                "Current Density Report JSON",
                data=build_combined_density_json(bundle),
                file_name=f"{Path(bundle['video_source']).stem}_density.json",
                mime="application/json",
                width="stretch",
            )

        with st.expander("Preview Current Processing Summary JSON"):
            st.json(bundle["summary_data"])

    if live_cmp and live_cmp.get("rows"):
        st.markdown("---")
        st.markdown(f"#### Current Live 4-Mode Comparison — `{live_cmp['video_source']}`")
        jp = Path(str(live_cmp.get("json_path", "")))
        cp = Path(str(live_cmp.get("csv_path", "")))
        c1, c2 = st.columns(2)
        with c1:
            if jp.exists():
                st.download_button(
                    "Current Live Comparison JSON",
                    data=jp.read_bytes(),
                    file_name=f"{Path(live_cmp['video_source']).stem}_comparison.json",
                    mime="application/json",
                    width="stretch",
                )
        with c2:
            if cp.exists():
                st.download_button(
                    "Current Live Comparison CSV",
                    data=cp.read_bytes(),
                    file_name=f"{Path(live_cmp['video_source']).stem}_comparison.csv",
                    mime="text/csv",
                    width="stretch",
                )
        st.dataframe(pd.DataFrame(live_cmp["rows"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
ROUTES = {
    "Overview": page_overview,
    "Video Analysis": page_video_analysis,
    "Performance Analytics": page_performance_analytics,
    "Heatmaps": page_heatmaps,
    "Reports": page_reports,
}
ROUTES[current_page]()
