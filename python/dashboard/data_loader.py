"""Data-loading, tracking-enabled execution, and export helpers for CROWDVISION.

Strictly reuses existing Stage 3–10 modules without modifying them or any
existing benchmark JSON/CSV/PNG files. Never invents fake detection or
benchmark data.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from python.dashboard.tracking import compute_people_metrics, track_people_in_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
VIDEOS_DIR = PROJECT_ROOT / "videos"
UPLOADS_DIR = VIDEOS_DIR / "uploads"
DASHBOARD_RUNS_DIR = DATA_DIR / "dashboard_runs"
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"


def safe_load_json(path: Path) -> Tuple[Optional[Dict[str, object]], str]:
    """Load a JSON file safely, returning ``(data, error_message)``."""
    if not path.exists():
        return None, f"File not found: {path.name}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, f"Unexpected JSON format in {path.name}."
        return data, ""
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON in {path.name}: {exc}"
    except OSError as exc:
        return None, f"Could not read {path.name}: {exc}"


def check_environment_status() -> Dict[str, bool]:
    """Check whether key model weights and compiled C++ binaries exist."""
    return {
        "yolo_model": MODEL_PATH.exists(),
        "openmp_binary": (PROJECT_ROOT / "cpp" / "build" / "openmp_processor").exists(),
        "mpi_binary": (PROJECT_ROOT / "cpp" / "build" / "mpi_processor").exists(),
        "hybrid_binary": (PROJECT_ROOT / "cpp" / "build" / "hybrid_processor").exists(),
    }


def list_available_videos() -> List[Path]:
    """List video files inside ``videos/`` and ``videos/uploads/``."""
    exts = {".mp4", ".avi", ".mov"}
    found: List[Path] = []
    for folder in (VIDEOS_DIR, UPLOADS_DIR):
        if folder.exists():
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix.lower() in exts:
                    found.append(f)
    return found


def save_uploaded_video(filename: str, data: bytes) -> Path:
    """Save an uploaded video into ``videos/uploads/`` without overwriting test videos."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    if not safe_name:
        safe_name = "uploaded_video.mp4"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = UPLOADS_DIR / f"{stamp}_{safe_name}"
    dest.write_bytes(data)
    return dest


def inspect_video_metadata(video_path: Path) -> Tuple[Optional[Dict[str, object]], str]:
    """Use existing ``VideoProcessor`` to read video metadata safely."""
    from python.processing.video_processor import VideoProcessor

    vp = VideoProcessor()
    try:
        ok, msg = vp.load_video(video_path)
        if not ok:
            return None, msg
        return vp.get_metadata(), ""
    except Exception as exc:
        return None, f"Could not inspect video: {exc}"
    finally:
        vp.release()


def load_dashboard_run_bundle(run_dir: Path) -> Optional[Dict[str, object]]:
    """Load one dashboard run bundle with accurate separated people metrics."""
    summary, _ = safe_load_json(run_dir / "run_summary.json")
    if summary is None:
        return None

    frames_dir = run_dir / "frames"
    det_dir = run_dir / "detections"
    den_dir = run_dir / "density"
    vis_dir = run_dir / "visualizations"
    hm_dir = run_dir / "heatmaps"

    density_files = sorted(den_dir.glob("*_density.json")) if den_dir.exists() else []
    frames: List[Dict[str, object]] = []
    frame_counts: List[int] = []
    frame_tid_lists: List[Optional[List[int]]] = []
    densities: List[float] = []
    tracking_enabled = bool(summary.get("tracking_enabled", False))

    for df in density_files:
        rep, _ = safe_load_json(df)
        if not rep:
            continue
        stem = df.name.replace("_density.json", "")
        fname = str(rep.get("filename", f"{stem}.jpg"))
        pcount = int(rep.get("total_people", 0))
        frame_counts.append(pcount)
        densities.append(float(rep.get("overall_density", 0.0)))

        # Read track_ids from detection JSON if present
        det_json_data, _ = safe_load_json(det_dir / f"{stem}_detections.json")
        tids: Optional[List[int]] = None
        if det_json_data and det_json_data.get("tracking_enabled"):
            tids = [int(t) for t in det_json_data.get("track_ids", [])]
            tracking_enabled = True
        frame_tid_lists.append(tids)

        orig = frames_dir / fname
        vis_img = vis_dir / f"{stem}_visualized.jpg"
        hm_img = hm_dir / f"{stem}_heatmap.jpg"
        det_img = det_dir / f"{stem}_detected.jpg"

        frames.append(
            {
                "stem": stem,
                "filename": fname,
                "report": rep,
                "track_ids": tids if tids is not None else [],
                "original_path": orig if orig.exists() else None,
                "detected_path": det_img if det_img.exists() else None,
                "visualization_path": vis_img if vis_img.exists() else None,
                "heatmap_path": hm_img if hm_img.exists() else None,
            }
        )

    people_metrics = compute_people_metrics(
        frame_counts=frame_counts,
        frame_track_id_lists=frame_tid_lists,
        tracking_enabled=tracking_enabled,
    )

    num_frames = people_metrics["num_frames"]
    avg_density = (sum(densities) / num_frames) if num_frames > 0 else 0.0

    # Overall status uses AVERAGE per-frame density (never accumulated across video!)
    if avg_density < 5.0:
        overall_status = "Low"
    elif avg_density < 15.0:
        overall_status = "Medium"
    elif avg_density < 30.0:
        overall_status = "High"
    else:
        overall_status = "Critical"

    proc_time_ms: Optional[float] = None
    proc_fps: Optional[float] = None
    timings = summary.get("timings_ms")
    if isinstance(timings, dict) and timings.get("full_pipeline_wall_clock") is not None:
        proc_time_ms = float(timings["full_pipeline_wall_clock"])
        if proc_time_ms > 0 and num_frames > 0:
            proc_fps = num_frames / (proc_time_ms / 1000.0)

    return {
        "run_dir": str(run_dir),
        "video_source": str(summary.get("video_source", run_dir.name)),
        "mode": str(summary.get("processing_mode", "Unknown")),
        "total_frames": num_frames,
        "total_person_detections": people_metrics["total_person_detections"],
        "avg_people_per_frame": people_metrics["avg_people_per_frame"],
        "peak_crowd_count": people_metrics["peak_crowd_count"],
        "unique_people_tracked": people_metrics["unique_people_tracked"],
        "tracking_enabled": people_metrics["tracking_enabled"],
        "tracking_method": str(summary.get("tracking_method", "N/A")),
        "avg_density": round(avg_density, 2),
        "overall_status": overall_status if num_frames > 0 else "N/A",
        "processing_time_ms": round(proc_time_ms, 2) if proc_time_ms is not None else None,
        "processing_fps": round(proc_fps, 2) if proc_fps is not None else None,
        "frames": frames,
        "summary_data": summary,
        "summary_path": run_dir / "run_summary.json",
    }


def build_frame_results_csv(bundle: Dict[str, object]) -> bytes:
    """Build CSV bytes of per-frame results for the current run."""
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "frame_filename",
            "people_in_frame",
            "unique_track_ids_in_frame",
            "overall_density_per_100k_px",
            "density_status",
        ],
    )
    writer.writeheader()
    for f in bundle.get("frames", []):
        rep = f["report"]
        tids = f.get("track_ids", [])
        writer.writerow(
            {
                "frame_filename": f["filename"],
                "people_in_frame": int(rep.get("total_people", 0)),
                "unique_track_ids_in_frame": ";".join(str(t) for t in tids) if tids else "",
                "overall_density_per_100k_px": float(rep.get("overall_density", 0.0)),
                "density_status": str(rep.get("overall_level", "Low")),
            }
        )
    return buf.getvalue().encode("utf-8")


def build_combined_density_json(bundle: Dict[str, object]) -> str:
    """Build a combined JSON string of all per-frame density reports in the current run."""
    payload = {
        "video_source": bundle.get("video_source"),
        "processing_mode": bundle.get("mode"),
        "num_frames": bundle.get("total_frames"),
        "avg_people_per_frame": bundle.get("avg_people_per_frame"),
        "peak_crowd_count": bundle.get("peak_crowd_count"),
        "unique_people_tracked": bundle.get("unique_people_tracked"),
        "total_person_detections": bundle.get("total_person_detections"),
        "tracking_enabled": bundle.get("tracking_enabled"),
        "frames": [f["report"] for f in bundle.get("frames", [])],
    }
    return json.dumps(payload, indent=2)


def execute_pipeline_mode(
    video_path: Path,
    mode: str,
    interval: int = 15,
    confidence_threshold: float = 0.40,
    omp_threads: int = 2,
    mpi_processes: int = 2,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Optional[Path], Optional[Dict[str, object]], str]:
    """Execute any of the 4 existing modes WITH genuine ByteTrack tracking.

    Reuses ``VideoProcessor``, ``PersonDetector``, ``DensityEstimator``,
    ``CrowdVisualizer``, ``OpenMPPipeline``, ``MPIPipeline``, and ``HybridPipeline``
    without modifying any Stage 1–10 source files.
    """
    if not video_path.exists():
        return None, None, f"Video file not found: {video_path}"
    if not MODEL_PATH.exists():
        return None, None, f"YOLO model not found at {MODEL_PATH}."

    from python.detection.person_detector import PersonDetector
    from python.processing.crowd_visualizer import CrowdVisualizer
    from python.processing.density_estimator import DensityEstimator
    from python.processing.video_processor import VideoProcessor

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    mode_slug = re.sub(r"[^a-z0-9]+", "_", mode.lower()).strip("_")
    run_dir = DASHBOARD_RUNS_DIR / f"{stamp}_{mode_slug}"
    frames_out = run_dir / "frames"
    det_out = run_dir / "detections"
    den_out = run_dir / "density"
    vis_out = run_dir / "visualizations"
    hm_out = run_dir / "heatmaps"
    for d in (frames_out, det_out, den_out, vis_out, hm_out):
        d.mkdir(parents=True, exist_ok=True)

    def _notify(pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    try:
        _notify(0.08, "Loading YOLOv8n + ByteTrack on CPU...")
        detector = PersonDetector(
            model_path=MODEL_PATH,
            confidence_threshold=confidence_threshold,
            device="cpu",
        )
        ok, msg = detector.load_model()
        if not ok:
            return None, None, msg

        visualizer = CrowdVisualizer()
        wall_start = time.perf_counter()

        # 1. Extract frames sequentially
        _notify(0.18, "Extracting frames with OpenCV...")
        with VideoProcessor(video_path) as vp:
            if not vp.is_loaded:
                return None, None, vp.last_error
            vp.extract_frames(output_dir=frames_out, interval=interval)

        frame_files = sorted(frames_out.glob("*.jpg"))
        if not frame_files:
            return None, None, "No frames could be extracted from the selected video."

        # 2. YOLOv8n + ByteTrack per frame (tracks unique person IDs!)
        frame_inputs: List[Dict[str, object]] = []
        det_results: List[Dict[str, object]] = []
        loaded_images: List[Tuple[Path, object]] = []
        frame_counts: List[int] = []
        frame_tid_lists: List[Optional[List[int]]] = []
        tracking_enabled = True
        tracking_method = "ByteTrack (Ultralytics)"

        for i, fpath in enumerate(frame_files):
            frac = 0.22 + 0.48 * ((i + 1) / len(frame_files))
            _notify(frac, f"Detecting & tracking frame {i + 1}/{len(frame_files)} ({mode})...")
            det_res = track_people_in_frame(
                detector=detector,
                image_path=fpath,
                output_dir=det_out,
                save_annotated=True,
            )
            if not det_res.get("tracking_enabled"):
                tracking_enabled = False
                tracking_method = str(det_res.get("tracking_method", "Unavailable"))

            (det_out / f"{fpath.stem}_detections.json").write_text(
                json.dumps(det_res, indent=2), encoding="utf-8"
            )
            det_results.append(det_res)
            frame_counts.append(int(det_res["person_count"]))
            frame_tid_lists.append(det_res["track_ids"] if det_res.get("tracking_enabled") else None)

            img = visualizer.load_image(fpath)
            h, w = img.shape[:2]
            loaded_images.append((fpath, img))
            frame_inputs.append(
                {
                    "frame_index": i,
                    "filename": fpath.name,
                    "image_width": int(w),
                    "image_height": int(h),
                    "detections": det_res["detections"],
                }
            )

        # 3. Density calculation via the selected engine
        _notify(0.75, f"Computing crowd density ({mode})...")
        extra_parallel_meta: Dict[str, object] = {}

        if mode == "Sequential":
            estimator = DensityEstimator(rows=2, columns=2)
            density_reports = [
                estimator.process_detection_result(
                    det_res,
                    image_width=int(inp["image_width"]),
                    image_height=int(inp["image_height"]),
                )
                for det_res, inp in zip(det_results, frame_inputs)
            ]
            workers_meta = {"mpi_processes": 1, "omp_threads": 1, "total_workers": 1}

        elif mode == "OpenMP":
            from python.processing.openmp_pipeline import OpenMPPipeline

            omp_pipe = OpenMPPipeline(project_root=PROJECT_ROOT)
            omp_payload = omp_pipe.run_openmp_density(frame_inputs, num_threads=omp_threads)
            density_reports = omp_payload["frames"]
            extra_parallel_meta = {
                "openmp_compute_time_ms": round(float(omp_payload["compute_time_ms"]), 6),
                "openmp_bridge_wall_time_ms": omp_payload["bridge_wall_time_ms"],
                "actual_threads_used": omp_payload["actual_threads_used"],
            }
            workers_meta = {
                "mpi_processes": 1,
                "omp_threads": omp_payload["actual_threads_used"],
                "total_workers": omp_payload["actual_threads_used"],
            }

        elif mode == "MPI":
            from python.processing.mpi_pipeline import MPIPipeline

            mpi_pipe = MPIPipeline(project_root=PROJECT_ROOT)
            mpi_payload = mpi_pipe.run_mpi_density(
                frame_inputs,
                num_processes=mpi_processes,
                oversubscribe=(mpi_processes > 4),
            )
            density_reports = mpi_payload["frames"]
            extra_parallel_meta = {
                "mpi_compute_time_ms": round(float(mpi_payload["mpi_compute_time_ms"]), 6),
                "mpi_comm_time_ms": round(float(mpi_payload["mpi_comm_time_ms"]), 6),
                "mpi_bridge_wall_time_ms": mpi_payload["bridge_wall_time_ms"],
                "world_size": mpi_payload["world_size"],
                "rank_stats": mpi_payload["rank_stats"],
            }
            workers_meta = {
                "mpi_processes": mpi_payload["world_size"],
                "omp_threads": 1,
                "total_workers": mpi_payload["world_size"],
            }

        elif mode == "Hybrid MPI + OpenMP":
            from python.processing.hybrid_pipeline import HybridPipeline

            hyb_pipe = HybridPipeline(project_root=PROJECT_ROOT)
            hyb_payload = hyb_pipe.run_hybrid_density(
                frame_inputs,
                num_processes=mpi_processes,
                omp_threads=omp_threads,
                oversubscribe=(mpi_processes > 4),
            )
            density_reports = hyb_payload["frames"]
            extra_parallel_meta = {
                "mpi_compute_time_ms": round(float(hyb_payload["mpi_compute_time_ms"]), 6),
                "mpi_comm_time_ms": round(float(hyb_payload["mpi_comm_time_ms"]), 6),
                "hybrid_bridge_wall_time_ms": hyb_payload["bridge_wall_time_ms"],
                "world_size": hyb_payload["world_size"],
                "total_workers_actual": hyb_payload["total_workers_actual"],
                "mpi_thread_level": hyb_payload["mpi_thread_level"],
                "rank_stats": hyb_payload["rank_stats"],
            }
            workers_meta = {
                "mpi_processes": hyb_payload["world_size"],
                "omp_threads": omp_threads,
                "total_workers": hyb_payload["total_workers_actual"],
            }
        else:
            return None, None, f"Unsupported processing mode: {mode}"

        # Save per-frame density JSON reports
        for fpath, rep in zip(frame_files, density_reports):
            (den_out / f"{fpath.stem}_density.json").write_text(
                json.dumps(rep, indent=2), encoding="utf-8"
            )

        # 4. Generate density grid overlays & heatmaps
        _notify(0.88, "Generating density overlays and heatmaps...")
        for (fpath, img), inp, rep in zip(loaded_images, frame_inputs, density_reports):
            h, w = img.shape[:2]
            grid_img = visualizer.draw_density_grid(img, rep)
            raw_hm = visualizer.generate_heatmap(h, w, inp["detections"])
            hm_img = visualizer.overlay_heatmap(img, raw_hm)
            visualizer.save_visualization(grid_img, vis_out / f"{fpath.stem}_visualized.jpg")
            visualizer.save_heatmap(hm_img, hm_out / f"{fpath.stem}_heatmap.jpg")

        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        people_metrics = compute_people_metrics(
            frame_counts=frame_counts,
            frame_track_id_lists=frame_tid_lists,
            tracking_enabled=tracking_enabled,
        )
        fps_val = (len(frame_files) / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0

        summary: Dict[str, object] = {
            "processing_mode": mode,
            "video_source": video_path.name,
            "num_frames": len(frame_files),
            "interval": interval,
            "confidence_threshold": confidence_threshold,
            "tracking_enabled": people_metrics["tracking_enabled"],
            "tracking_method": tracking_method,
            "unique_people_tracked": people_metrics["unique_people_tracked"],
            "avg_people_per_frame": people_metrics["avg_people_per_frame"],
            "peak_crowd_count": people_metrics["peak_crowd_count"],
            "total_person_detections": people_metrics["total_person_detections"],
            "fps": round(fps_val, 2),
            "timings_ms": {"full_pipeline_wall_clock": round(wall_ms, 3)},
            "workers": workers_meta,
            "output_root": str(run_dir),
            **extra_parallel_meta,
        }
        (run_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        _notify(1.0, f"{mode} analysis complete!")
        return run_dir, summary, ""
    except Exception as exc:
        return None, None, f"Processing failed: {exc}"


def execute_all_modes_comparison(
    video_path: Path,
    interval: int = 15,
    confidence_threshold: float = 0.40,
    omp_threads: int = 4,
    mpi_processes: int = 2,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Optional[Path], Optional[Dict[str, object]], str]:
    """Run ALL 4 modes on the exact same video and save live comparison results."""
    if not video_path.exists():
        return None, None, f"Video file not found: {video_path}"
    if not MODEL_PATH.exists():
        return None, None, f"YOLO model not found at {MODEL_PATH}."

    def _notify(pct: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    compare_dir = DASHBOARD_RUNS_DIR / f"{stamp}_compare_all"
    compare_dir.mkdir(parents=True, exist_ok=True)

    mode_specs = [
        ("Sequential", 1, 1),
        ("OpenMP", 1, omp_threads),
        ("MPI", mpi_processes, 1),
        ("Hybrid MPI + OpenMP", mpi_processes, omp_threads),
    ]

    comparison_rows: List[Dict[str, object]] = []
    primary_run_dir: Optional[Path] = None
    primary_summary: Optional[Dict[str, object]] = None
    seq_wall_ms = 0.0

    for idx, (mode_name, m_procs, o_threads) in enumerate(mode_specs):
        base_pct = idx / len(mode_specs)
        span = 1.0 / len(mode_specs)

        def _mode_cb(inner_pct: float, msg: str, _b=base_pct, _s=span, _m=mode_name) -> None:
            _notify(_b + inner_pct * _s, f"[{idx + 1}/4 {mode_name}] {msg}")

        run_dir, summary, err = execute_pipeline_mode(
            video_path=video_path,
            mode=mode_name,
            interval=interval,
            confidence_threshold=confidence_threshold,
            omp_threads=o_threads,
            mpi_processes=m_procs,
            progress_cb=_mode_cb,
        )
        if err or run_dir is None or summary is None:
            return None, None, f"{mode_name} failed during comparison: {err}"

        wall_ms = float(summary["timings_ms"]["full_pipeline_wall_clock"])
        frames_cnt = int(summary["num_frames"])
        actual_w = summary.get("workers", {})
        eff_p = int(actual_w.get("mpi_processes", m_procs))
        eff_t = int(actual_w.get("omp_threads", o_threads))
        total_workers = max(1, int(actual_w.get("total_workers", m_procs * o_threads)))
        fps_val = float(summary.get("fps", 0.0))

        if mode_name == "Sequential":
            seq_wall_ms = wall_ms
            primary_run_dir = run_dir
            primary_summary = summary

        speedup = (seq_wall_ms / wall_ms) if seq_wall_ms > 0 and wall_ms > 0 else 0.0
        efficiency = (speedup / float(total_workers)) * 100.0 if total_workers > 0 else 0.0

        label_suffix = ""
        if mode_name == "OpenMP":
            label_suffix = f" ({eff_t}T)"
        elif mode_name == "MPI":
            label_suffix = f" ({eff_p}P)"
        elif mode_name == "Hybrid MPI + OpenMP":
            label_suffix = f" ({eff_p}P×{eff_t}T)"

        comparison_rows.append(
            {
                "family": mode_name.split()[0],
                "mode": f"{mode_name}{label_suffix}",
                "mpi_processes": eff_p,
                "omp_threads": eff_t,
                "total_workers": total_workers,
                "frames": frames_cnt,
                "avg_time_ms": round(wall_ms, 3),
                "fps": round(fps_val, 2),
                "speedup": round(speedup, 3),
                "efficiency_percent": round(efficiency, 2),
                "unique_people_tracked": summary.get("unique_people_tracked"),
                "avg_people_per_frame": summary.get("avg_people_per_frame"),
                "peak_crowd_count": summary.get("peak_crowd_count"),
                "total_person_detections": summary.get("total_person_detections"),
                "slower_than_sequential": wall_ms > seq_wall_ms if seq_wall_ms > 0 else False,
            }
        )

    payload: Dict[str, object] = {
        "benchmark_type": "Live End-to-End Comparison",
        "video_source": video_path.name,
        "video_path": str(video_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "interval": interval,
        "confidence_threshold": confidence_threshold,
        "num_frames": primary_summary["num_frames"] if primary_summary else 0,
        "omp_threads_requested": omp_threads,
        "mpi_processes_requested": mpi_processes,
        "primary_run_dir": str(primary_run_dir) if primary_run_dir else None,
        "rows": comparison_rows,
    }

    json_path = compare_dir / "comparison_summary.json"
    csv_path = compare_dir / "comparison_summary.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = [
        "family",
        "mode",
        "mpi_processes",
        "omp_threads",
        "total_workers",
        "frames",
        "avg_time_ms",
        "fps",
        "speedup",
        "efficiency_percent",
        "unique_people_tracked",
        "avg_people_per_frame",
        "peak_crowd_count",
        "total_person_detections",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in comparison_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    payload["json_path"] = str(json_path)
    payload["csv_path"] = str(csv_path)
    payload["compare_dir"] = str(compare_dir)

    _notify(1.0, "All 4 modes completed and compared!")
    return compare_dir, payload, ""
