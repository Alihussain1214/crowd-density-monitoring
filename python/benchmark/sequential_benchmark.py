"""Audited sequential performance benchmark for the crowd monitoring pipeline.

Stage 7 (audited & corrected) establishes a mathematically consistent
**Sequential CPU baseline** using ``time.perf_counter()``.

Key methodological guarantees:
1. **Single-run end-to-end accounting:** Every pipeline stage (extraction,
   detection, density estimation, grid drawing, heatmap overlay, and file
   saving) is timed *inline inside one outer end-to-end steady-state run* on
   the same workload. Therefore:
       sum(stage totals) + measured_overhead == full_pipeline_wall_time
2. **Exact per-frame statistics:** ``min``, ``avg``, and ``max`` are computed
   strictly from the *same* list of per-frame measurements, guaranteeing:
       min <= avg <= max
   Any outer setup/cleanup overhead is reported separately in ``overhead_ms``.
3. **Honest heatmap labeling:** ``synthetic_test.mp4`` has 0 real people, so
   its empty heatmap skips Gaussian blur. The end-to-end stage is explicitly
   labeled as an *empty heatmap* (and excluded from misleading FPS comparisons).
   A separate synthetic *populated heatmap* benchmark (8 synthetic people) is
   executed and clearly tagged as ``separate-synthetic-profile``.
4. **Cold-start separation:** Model loading and warm-up inference are timed
   separately before the steady-state run and clearly documented.

NOTE: Strictly **Sequential CPU only**. No OpenMP, MPI, multiprocessing, or
threading is used here, and no parallel speedup/efficiency is calculated.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.detection.person_detector import PersonDetector  # noqa: E402
from python.processing.crowd_visualizer import CrowdVisualizer  # noqa: E402
from python.processing.density_estimator import DensityEstimator  # noqa: E402
from python.processing.video_processor import VideoProcessor  # noqa: E402


# Fixed synthetic person detections used ONLY for separate populated-heatmap
# profiling (never mixed into the real end-to-end detection counts).
SYNTHETIC_POPULATED_DETECTIONS: List[Dict[str, object]] = [
    {"class_id": 0, "class_name": "person", "confidence": 0.90, "bbox": {"x1": 20, "y1": 20, "x2": 55, "y2": 80}},
    {"class_id": 0, "class_name": "person", "confidence": 0.88, "bbox": {"x1": 70, "y1": 30, "x2": 105, "y2": 95}},
    {"class_id": 0, "class_name": "person", "confidence": 0.84, "bbox": {"x1": 110, "y1": 15, "x2": 145, "y2": 75}},
    {"class_id": 0, "class_name": "person", "confidence": 0.92, "bbox": {"x1": 180, "y1": 25, "x2": 215, "y2": 85}},
    {"class_id": 0, "class_name": "person", "confidence": 0.81, "bbox": {"x1": 240, "y1": 30, "x2": 280, "y2": 90}},
    {"class_id": 0, "class_name": "person", "confidence": 0.87, "bbox": {"x1": 35, "y1": 135, "x2": 75, "y2": 205}},
    {"class_id": 0, "class_name": "person", "confidence": 0.89, "bbox": {"x1": 185, "y1": 130, "x2": 225, "y2": 200}},
    {"class_id": 0, "class_name": "person", "confidence": 0.86, "bbox": {"x1": 230, "y1": 140, "x2": 270, "y2": 210}},
]


class SequentialBenchmark:
    """Measures sequential CPU execution time with strict timing consistency."""

    PROCESSING_MODE = "Sequential"

    def __init__(
        self,
        project_root: Optional[str | Path] = None,
        benchmarks_dir: Optional[str | Path] = None,
        graphs_dir: Optional[str | Path] = None,
    ) -> None:
        """Configure output folders for benchmark data and graphs."""
        self.project_root = Path(project_root) if project_root else _PROJECT_ROOT
        self.benchmarks_dir = (
            Path(benchmarks_dir)
            if benchmarks_dir
            else self.project_root / "results" / "benchmarks"
        )
        self.graphs_dir = (
            Path(graphs_dir)
            if graphs_dir
            else self.project_root / "results" / "graphs"
        )
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def calculate_avg_time_ms(total_time_ms: float, num_frames: int) -> float:
        """Return average time per frame in milliseconds (safe for 0 frames)."""
        if num_frames <= 0:
            return 0.0
        return total_time_ms / float(num_frames)

    @staticmethod
    def calculate_fps(num_frames: int, total_time_sec: float) -> float:
        """Return frames per second (safe for 0 frames or 0 seconds)."""
        if num_frames <= 0 or total_time_sec <= 0.0:
            return 0.0
        return float(num_frames) / total_time_sec

    def build_component_record(
        self,
        component: str,
        frame_times_ms: List[float],
        total_wall_time_ms: Optional[float] = None,
        scope: str = "end-to-end-stage",
        notes: str = "",
        fps_meaningful: bool = True,
        extra: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Build a standardized, mathematically consistent timing record.

        ``avg_time_per_frame_ms``, ``min_time_per_frame_ms``, and
        ``max_time_per_frame_ms`` are ALWAYS computed strictly from
        ``frame_times_ms`` so that ``min <= avg <= max`` holds unconditionally.
        If ``total_wall_time_ms`` is supplied (e.g., an outer timer that also
        covers setup/teardown), the difference is recorded in ``overhead_ms``.
        """
        num_frames = len(frame_times_ms)
        sum_frame_ms = float(sum(frame_times_ms))
        measured_total_ms = (
            float(total_wall_time_ms) if total_wall_time_ms is not None else sum_frame_ms
        )
        overhead_ms = max(0.0, measured_total_ms - sum_frame_ms)

        avg_ms = self.calculate_avg_time_ms(sum_frame_ms, num_frames)
        min_ms = min(frame_times_ms) if num_frames > 0 else 0.0
        max_ms = max(frame_times_ms) if num_frames > 0 else 0.0

        # Mathematical invariant check (small tolerance for float precision).
        if num_frames > 0:
            assert min_ms - 1e-9 <= avg_ms <= max_ms + 1e-9, (
                f"Timing invariant violated for '{component}': "
                f"min={min_ms}, avg={avg_ms}, max={max_ms}"
            )

        total_time_sec = measured_total_ms / 1000.0
        fps_basis_sec = sum_frame_ms / 1000.0 if scope == "end-to-end-stage" else total_time_sec
        fps = self.calculate_fps(num_frames, fps_basis_sec) if fps_meaningful else 0.0

        record: Dict[str, object] = {
            "component": component,
            "scope": scope,
            "frames_processed": num_frames,
            "total_time_ms": round(measured_total_ms, 3),
            "sum_of_frame_times_ms": round(sum_frame_ms, 3),
            "overhead_ms": round(overhead_ms, 3),
            "total_time_sec": round(total_time_sec, 6),
            "avg_time_per_frame_ms": round(avg_ms, 3),
            "min_time_per_frame_ms": round(min_ms, 3),
            "max_time_per_frame_ms": round(max_ms, 3),
            "fps": round(fps, 2) if fps_meaningful else None,
            "throughput_frames_per_sec": round(fps, 2) if fps_meaningful else None,
            "fps_meaningful": fps_meaningful,
            "processing_mode": self.PROCESSING_MODE,
            "notes": notes,
        }
        if extra:
            record.update(extra)
        return record

    @staticmethod
    def collect_system_info() -> Dict[str, object]:
        """Collect actual CPU, RAM, and software version metadata."""
        cpu_model = platform.processor() or "Unknown"
        cpuinfo_path = Path("/proc/cpuinfo")
        if cpuinfo_path.exists():
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break

        logical_cores = None
        physical_cores = None
        total_ram_gb = None
        available_ram_gb = None
        try:
            import psutil

            logical_cores = psutil.cpu_count(logical=True)
            physical_cores = psutil.cpu_count(logical=False)
            vm = psutil.virtual_memory()
            total_ram_gb = round(vm.total / (1024 ** 3), 2)
            available_ram_gb = round(vm.available / (1024 ** 3), 2)
        except Exception:
            pass

        torch_version = "not installed"
        cuda_available = False
        try:
            import torch

            torch_version = torch.__version__
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            pass

        ultralytics_version = "not installed"
        try:
            import ultralytics

            ultralytics_version = ultralytics.__version__
        except Exception:
            pass

        return {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "cpu_model": cpu_model,
            "physical_cores": physical_cores,
            "logical_cores": logical_cores,
            "total_ram_gb": total_ram_gb,
            "available_ram_gb": available_ram_gb,
            "python_version": platform.python_version(),
            "opencv_version": cv2.__version__,
            "torch_version": torch_version,
            "ultralytics_version": ultralytics_version,
            "cuda_available": cuda_available,
        }

    def benchmark_populated_heatmap_profile(
        self,
        reference_frame_path: Path,
        num_iterations: int = 6,
    ) -> Dict[str, object]:
        """Separately profile populated heatmap generation using synthetic people.

        Because ``synthetic_test.mp4`` contains 0 real people, this separate
        profiling run exercises Gaussian blur, ``COLORMAP_JET``, and alpha
        blending using 8 fixed synthetic person bounding boxes.
        """
        visualizer = CrowdVisualizer()
        image = visualizer.load_image(reference_frame_path)
        height, width = image.shape[:2]

        # Warm-up pass (not counted in measured iterations)
        warmup_hm = visualizer.generate_heatmap(height, width, SYNTHETIC_POPULATED_DETECTIONS)
        _ = visualizer.overlay_heatmap(image, warmup_hm)

        times_ms: List[float] = []
        non_empty_verified = False

        for _ in range(num_iterations):
            t0 = time.perf_counter()
            raw_hm = visualizer.generate_heatmap(height, width, SYNTHETIC_POPULATED_DETECTIONS)
            overlaid = visualizer.overlay_heatmap(image, raw_hm)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if np.any(raw_hm > 0) and not np.array_equal(overlaid, image):
                non_empty_verified = True

        return self.build_component_record(
            component="Heatmap (Separate Synthetic: 8 People)",
            frame_times_ms=times_ms,
            scope="separate-synthetic-profile",
            notes=(
                "SEPARATE PROFILE (not part of end-to-end sum): Gaussian blur + "
                "COLORMAP_JET + alpha overlay with 8 synthetic person boxes "
                f"on {width}x{height} frame"
            ),
            fps_meaningful=True,
            extra={
                "synthetic_person_count": len(SYNTHETIC_POPULATED_DETECTIONS),
                "non_empty_hotspots_verified": non_empty_verified,
                "resolution": f"{width}x{height}",
            },
        )

    def run_single_end_to_end_benchmark(
        self,
        video_path: Path,
        detector: PersonDetector,
        interval: int = 15,
    ) -> Dict[str, object]:
        """Run the complete steady-state pipeline ONCE and time every stage inline.

        Guarantees zero double-counting and exact reconciliation:
            sum(stage totals) + overhead_ms == full_pipeline_wall_time_ms
        """
        estimator = DensityEstimator(rows=2, columns=2)
        visualizer = CrowdVisualizer()

        extract_times_ms: List[float] = []
        load_frame_times_ms: List[float] = []
        detect_times_ms: List[float] = []
        pure_infer_times_ms: List[float] = []
        density_times_ms: List[float] = []
        grid_draw_times_ms: List[float] = []
        heatmap_times_ms: List[float] = []
        save_times_ms: List[float] = []
        per_frame_pipeline_ms: List[float] = []

        total_people = 0
        video_open_ms = 0.0
        metadata: Dict[str, object] = {}

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            frames_out = root / "frames"
            det_out = root / "detections"
            den_out = root / "density"
            vis_out = root / "visualizations"
            hm_out = root / "heatmaps"
            for folder in (frames_out, det_out, den_out, vis_out, hm_out):
                folder.mkdir(parents=True, exist_ok=True)

            # Single outer wall-clock timer covering the entire steady-state run.
            pipeline_wall_start = time.perf_counter()

            # Stage A: Open video and extract frames sequentially.
            t_open = time.perf_counter()
            processor = VideoProcessor()
            ok, msg = processor.load_video(video_path)
            video_open_ms = (time.perf_counter() - t_open) * 1000.0
            if not ok:
                processor.release()
                raise RuntimeError(msg)

            metadata = processor.get_metadata()
            t_extract = time.perf_counter()
            extracted_count = processor.extract_frames(output_dir=frames_out, interval=interval)
            extract_total_ms = (time.perf_counter() - t_extract) * 1000.0
            processor.release()
            extract_times_ms.append(extract_total_ms)

            extracted_files = sorted(frames_out.glob("*.jpg"))
            if len(extracted_files) != extracted_count:
                raise RuntimeError(
                    f"Extracted count mismatch: expected {extracted_count}, found {len(extracted_files)}"
                )

            # Stages B-E: Process every extracted frame sequentially (same run!).
            for frame_path in extracted_files:
                frame_start = time.perf_counter()

                # Stage B: YOLO person detection (save_annotated=True included in detect time)
                t_det = time.perf_counter()
                det_result = detector.detect_people(
                    image_path=frame_path,
                    output_dir=det_out,
                    save_annotated=True,
                )
                detect_times_ms.append((time.perf_counter() - t_det) * 1000.0)
                pure_infer_times_ms.append(float(det_result["inference_time_ms"]))
                total_people += int(det_result["person_count"])

                # Stage C: Read frame once for downstream density/visualization stages
                t_load = time.perf_counter()
                image = visualizer.load_image(frame_path)
                load_frame_times_ms.append((time.perf_counter() - t_load) * 1000.0)
                height, width = image.shape[:2]

                # Stage D: Crowd density estimation + save density JSON
                t_den = time.perf_counter()
                density_report = estimator.process_detection_result(
                    detection_result=det_result,
                    image_width=int(width),
                    image_height=int(height),
                )
                estimator.save_results(
                    density_report, den_out / f"{frame_path.stem}_density.json"
                )
                density_times_ms.append((time.perf_counter() - t_den) * 1000.0)

                # Stage E1: Density grid drawing (in-memory)
                t_grid = time.perf_counter()
                grid_img = visualizer.draw_density_grid(image, density_report)
                grid_draw_times_ms.append((time.perf_counter() - t_grid) * 1000.0)

                # Stage E2: Heatmap generation + overlay (empty on 0-person frames)
                t_hm = time.perf_counter()
                raw_hm = visualizer.generate_heatmap(height, width, det_result["detections"])
                hm_img = visualizer.overlay_heatmap(image, raw_hm)
                heatmap_times_ms.append((time.perf_counter() - t_hm) * 1000.0)

                # Stage E3: Save visualization & heatmap JPGs
                t_save = time.perf_counter()
                visualizer.save_visualization(
                    grid_img, vis_out / f"{frame_path.stem}_visualized.jpg"
                )
                visualizer.save_heatmap(hm_img, hm_out / f"{frame_path.stem}_heatmap.jpg")
                save_times_ms.append((time.perf_counter() - t_save) * 1000.0)

                per_frame_pipeline_ms.append((time.perf_counter() - frame_start) * 1000.0)

            pipeline_wall_ms = (time.perf_counter() - pipeline_wall_start) * 1000.0

        # Build non-overlapping end-to-end stage records from THIS exact run.
        stage_video_open = self.build_component_record(
            component="1. Video Open",
            frame_times_ms=[video_open_ms],
            scope="end-to-end-stage",
            notes="Opening video container via cv2.VideoCapture (one-time per video)",
            fps_meaningful=False,
        )
        stage_extract = self.build_component_record(
            component="2. Frame Extraction (batch)",
            frame_times_ms=extract_times_ms,
            scope="end-to-end-stage",
            notes=(
                f"Sequential decode + save {len(extracted_files)} frames "
                f"(interval={interval}) from {metadata.get('total_frames', 0)} total frames"
            ),
            fps_meaningful=False,
            extra={
                "frames_extracted": len(extracted_files),
                "video_total_frames": metadata.get("total_frames"),
                "video_resolution": f"{metadata.get('width')}x{metadata.get('height')}",
            },
        )
        stage_detect = self.build_component_record(
            component="3. YOLO Person Detection",
            frame_times_ms=detect_times_ms,
            scope="end-to-end-stage",
            notes="End-to-end detect_people() incl. read, CPU inference, annotate, save",
            fps_meaningful=True,
            extra={
                "pure_inference_total_ms": round(sum(pure_infer_times_ms), 3),
                "pure_inference_avg_ms": round(
                    self.calculate_avg_time_ms(sum(pure_infer_times_ms), len(pure_infer_times_ms)), 3
                ),
                "pure_inference_min_ms": round(min(pure_infer_times_ms), 3)
                if pure_infer_times_ms
                else 0.0,
                "pure_inference_max_ms": round(max(pure_infer_times_ms), 3)
                if pure_infer_times_ms
                else 0.0,
                "total_people_detected": total_people,
            },
        )
        stage_frame_read = self.build_component_record(
            component="4. Frame Reload for Visualization",
            frame_times_ms=load_frame_times_ms,
            scope="end-to-end-stage",
            notes="OpenCV imread before density/grid/heatmap stages",
            fps_meaningful=True,
        )
        stage_density = self.build_component_record(
            component="5. Crowd Density Estimation",
            frame_times_ms=density_times_ms,
            scope="end-to-end-stage",
            notes="2x2 grid calculation + JSON save (no tempdir overhead in per-frame list)",
            fps_meaningful=True,
        )
        stage_grid = self.build_component_record(
            component="6. Density Grid Drawing",
            frame_times_ms=grid_draw_times_ms,
            scope="end-to-end-stage",
            notes="OpenCV 2x2 grid & labels overlay (in-memory)",
            fps_meaningful=True,
        )
        heatmap_label = (
            "7. Heatmap Overlay (Empty, 0 People)"
            if total_people == 0
            else "7. Heatmap Overlay (Populated)"
        )
        stage_heatmap = self.build_component_record(
            component=heatmap_label,
            frame_times_ms=heatmap_times_ms,
            scope="end-to-end-stage",
            notes=(
                "Skipped Gaussian blur (0 detected people); NOT representative of real crowds"
                if total_people == 0
                else "Gaussian blur + COLORMAP_JET + alpha blend"
            ),
            fps_meaningful=(total_people > 0),
            extra={"is_empty_heatmap": (total_people == 0)},
        )
        stage_save = self.build_component_record(
            component="8. Visualization & Heatmap Save",
            frame_times_ms=save_times_ms,
            scope="end-to-end-stage",
            notes="Saving visualized JPG and heatmap JPG to disk",
            fps_meaningful=True,
        )

        end_to_end_stages = [
            stage_video_open,
            stage_extract,
            stage_detect,
            stage_frame_read,
            stage_density,
            stage_grid,
            stage_heatmap,
            stage_save,
        ]
        sum_of_stages_ms = sum(float(s["sum_of_frame_times_ms"]) for s in end_to_end_stages)
        unattributed_overhead_ms = max(0.0, pipeline_wall_ms - sum_of_stages_ms)

        # Full pipeline total uses the INDEPENDENT outer wall-clock timer!
        full_pipeline_record = self.build_component_record(
            component="Full Sequential Pipeline (Wall Clock)",
            frame_times_ms=per_frame_pipeline_ms,
            total_wall_time_ms=pipeline_wall_ms,
            scope="end-to-end-total",
            notes=(
                "Independent outer wall-clock timer covering stages 1-8 "
                "(excludes cold-start model load & warm-up)"
            ),
            fps_meaningful=True,
            extra={
                "sum_of_measured_stages_ms": round(sum_of_stages_ms, 3),
                "unattributed_overhead_ms": round(unattributed_overhead_ms, 3),
                "total_people_detected": total_people,
                "frames_extracted": len(extracted_files),
            },
        )

        return {
            "stages": end_to_end_stages,
            "full_pipeline": full_pipeline_record,
            "sum_of_stages_ms": round(sum_of_stages_ms, 3),
            "unattributed_overhead_ms": round(unattributed_overhead_ms, 3),
            "pipeline_wall_ms": round(pipeline_wall_ms, 3),
            "num_frames": len(extracted_files),
            "total_people_detected": total_people,
            "metadata": metadata,
        }

    def save_json(
        self,
        report: Dict[str, object],
        filename: str = "sequential_benchmark.json",
    ) -> Path:
        """Save the full benchmark report to JSON."""
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.benchmarks_dir / filename
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        return out_path

    def save_csv(
        self,
        component_records: List[Dict[str, object]],
        filename: str = "sequential_benchmark.csv",
    ) -> Path:
        """Save benchmark metrics as a CSV file with explicit scope labeling."""
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.benchmarks_dir / filename
        fieldnames = [
            "component",
            "scope",
            "frames_processed",
            "total_time_ms",
            "sum_of_frame_times_ms",
            "overhead_ms",
            "avg_time_per_frame_ms",
            "min_time_per_frame_ms",
            "max_time_per_frame_ms",
            "fps",
            "processing_mode",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in component_records:
                row = {
                    key: ("" if record.get(key) is None else record.get(key, ""))
                    for key in fieldnames
                }
                writer.writerow(row)
        return out_path

    def generate_graphs(self, component_records: List[Dict[str, object]]) -> List[str]:
        """Generate readable, honestly labeled Matplotlib PNG graphs."""
        if not component_records:
            return []

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        created_files: List[str] = []

        scope_colors = {
            "end-to-end-stage": "#2b6cb0",
            "end-to-end-total": "#1a365d",
            "separate-synthetic-profile": "#b45309",
        }
        legend_handles = [
            Patch(color="#2b6cb0", label="End-to-end stage (same run)"),
            Patch(color="#1a365d", label="Independent wall-clock total"),
            Patch(color="#b45309", label="Separate synthetic profile"),
        ]

        # Graph 1: Execution time (ms) with scope distinction
        names = [str(r["component"]) for r in component_records]
        totals = [float(r["total_time_ms"]) for r in component_records]
        colors = [scope_colors.get(str(r.get("scope", "")), "#4a5568") for r in component_records]

        fig, ax = plt.subplots(figsize=(11, 6))
        bars = ax.barh(names, totals, color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("Total Execution Time (ms)")
        ax.set_title("Stage 7 (Audited) — Sequential Execution Time Breakdown")
        max_total = max(totals) if totals else 1.0
        for bar, val in zip(bars, totals):
            ax.text(
                val + max_total * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f} ms",
                va="center",
                fontsize=8.5,
            )
        ax.set_xlim(0, max_total * 1.24)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5)
        fig.tight_layout()
        g1 = self.graphs_dir / "component_execution_time.png"
        fig.savefig(str(g1), dpi=130)
        plt.close(fig)
        created_files.append(str(g1))

        # Graph 2: Average time per frame (ms/frame) for per-frame measurements
        per_frame_recs = [
            r for r in component_records if int(r.get("frames_processed", 0)) > 1
        ]
        if per_frame_recs:
            pf_names = [str(r["component"]) for r in per_frame_recs]
            pf_avgs = [float(r["avg_time_per_frame_ms"]) for r in per_frame_recs]
            pf_colors = [
                scope_colors.get(str(r.get("scope", "")), "#4a5568") for r in per_frame_recs
            ]
            fig, ax = plt.subplots(figsize=(11, 5.5))
            bars = ax.barh(pf_names, pf_avgs, color=pf_colors)
            ax.invert_yaxis()
            ax.set_xlabel("Average Time per Frame (ms/frame)  [min <= avg <= max]")
            ax.set_title("Stage 7 (Audited) — Average Steady-State Time per Frame")
            max_avg = max(pf_avgs) if pf_avgs else 1.0
            for bar, val in zip(bars, pf_avgs):
                ax.text(
                    val + max_avg * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f} ms",
                    va="center",
                    fontsize=8.5,
                )
            ax.set_xlim(0, max_avg * 1.24)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5)
            fig.tight_layout()
            g2 = self.graphs_dir / "avg_time_per_frame.png"
            fig.savefig(str(g2), dpi=130)
            plt.close(fig)
            created_files.append(str(g2))

        # Graph 3: FPS comparison (ONLY meaningful steady-state tasks; empty heatmap excluded!)
        fps_recs = [
            r for r in component_records if r.get("fps_meaningful") and r.get("fps") is not None
        ]
        if fps_recs:
            fps_names = [str(r["component"]) for r in fps_recs]
            fps_vals = [float(r["fps"]) for r in fps_recs]
            fps_colors = [
                "#b45309" if str(r.get("scope")) == "separate-synthetic-profile" else "#059669"
                for r in fps_recs
            ]
            fig, ax = plt.subplots(figsize=(11, 5.5))
            bars = ax.barh(fps_names, fps_vals, color=fps_colors)
            ax.invert_yaxis()
            ax.set_xlabel("Throughput (Frames per Second — FPS, higher = faster)")
            ax.set_title(
                "Stage 7 (Audited) — Meaningful Component FPS (Empty Heatmap Excluded)"
            )
            max_fps = max(fps_vals) if fps_vals else 1.0
            for bar, val in zip(bars, fps_vals):
                ax.text(
                    val + max_fps * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f} FPS",
                    va="center",
                    fontsize=8.5,
                )
            ax.set_xlim(0, max_fps * 1.24)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            fps_legend = [
                Patch(color="#059669", label="End-to-end stage / total (same run)"),
                Patch(color="#b45309", label="Separate synthetic profile (8 people)"),
            ]
            ax.legend(handles=fps_legend, loc="lower right", fontsize=8.5)
            fig.tight_layout()
            g3 = self.graphs_dir / "component_fps_comparison.png"
            fig.savefig(str(g3), dpi=130)
            plt.close(fig)
            created_files.append(str(g3))

        return created_files

    def run_all(
        self,
        video_path: str | Path = "videos/synthetic_test.mp4",
        frames_dir: str | Path = "data/extracted_frames",
        model_path: str | Path = "models/yolov8n.pt",
        interval: int = 15,
        confidence_threshold: float = 0.40,
    ) -> Dict[str, object]:
        """Execute cold-start timing, single end-to-end run, and separate heatmap profile."""
        v_path = (
            self.project_root / video_path
            if not Path(video_path).is_absolute()
            else Path(video_path)
        )
        f_dir = (
            self.project_root / frames_dir
            if not Path(frames_dir).is_absolute()
            else Path(frames_dir)
        )
        m_path = (
            self.project_root / model_path
            if not Path(model_path).is_absolute()
            else Path(model_path)
        )

        ref_frames = sorted(f_dir.glob("*.jpg"))
        if not ref_frames:
            raise FileNotFoundError(
                f"No reference JPG frames found in '{f_dir}'. Run Stage 3 first."
            )

        errors: List[str] = []
        sys_info = self.collect_system_info()

        # 1. Cold-start model loading & warm-up (measured separately before pipeline!)
        detector = PersonDetector(
            model_path=m_path,
            confidence_threshold=confidence_threshold,
            device="cpu",
        )
        t_load = time.perf_counter()
        ok, msg = detector.load_model()
        model_load_ms = (time.perf_counter() - t_load) * 1000.0
        if not ok:
            raise RuntimeError(msg)

        t_warmup = time.perf_counter()
        detector.detect_people(ref_frames[0], output_dir=None, save_annotated=False)
        warmup_ms = (time.perf_counter() - t_warmup) * 1000.0

        # 2. Single consistent steady-state end-to-end pipeline run
        e2e = self.run_single_end_to_end_benchmark(
            video_path=v_path,
            detector=detector,
            interval=interval,
        )

        # 3. Separate synthetic populated-heatmap profiling run (8 synthetic people)
        populated_hm_profile = self.benchmark_populated_heatmap_profile(
            reference_frame_path=ref_frames[0],
            num_iterations=e2e["num_frames"] or 6,
        )

        # Combined table for CSV & graphs (each row clearly tagged by 'scope')
        all_records: List[Dict[str, object]] = (
            list(e2e["stages"]) + [e2e["full_pipeline"], populated_hm_profile]
        )

        graph_files: List[str] = []
        try:
            graph_files = self.generate_graphs(all_records)
        except Exception as exc:
            errors.append(f"Graph generation failed: {type(exc).__name__}: {exc}")

        full_rec = e2e["full_pipeline"]
        cold_total_ms = round(model_load_ms + warmup_ms + float(full_rec["total_time_ms"]), 3)

        report: Dict[str, object] = {
            "project_name": "Crowd Density Monitoring System Using Hybrid Parallel Computing",
            "stage": "Stage 7 (Audited) — Sequential Performance Benchmarking",
            "benchmark_datetime_utc": datetime.now(timezone.utc).isoformat(),
            "processing_mode": self.PROCESSING_MODE,
            "system_info": sys_info,
            "yolo_model": m_path.name,
            "video_source": v_path.name,
            "num_frames": e2e["num_frames"],
            "total_people_detected": e2e["total_people_detected"],
            "cold_start_measurements": {
                "model_load_time_ms": round(model_load_ms, 3),
                "warmup_inference_time_ms": round(warmup_ms, 3),
                "included_in_steady_state_pipeline": False,
            },
            "end_to_end_includes": {
                "model_loading": False,
                "warmup": False,
                "video_open": True,
                "frame_extraction": True,
                "person_detection": True,
                "frame_reload_for_visualization": True,
                "density_estimation": True,
                "density_grid_drawing": True,
                "heatmap_generation_empty": (e2e["total_people_detected"] == 0),
                "file_saving": True,
            },
            "accounting_check": {
                "sum_of_measured_stages_ms": e2e["sum_of_stages_ms"],
                "unattributed_overhead_ms": e2e["unattributed_overhead_ms"],
                "full_pipeline_wall_time_ms": e2e["pipeline_wall_ms"],
                "stages_plus_overhead_ms": round(
                    e2e["sum_of_stages_ms"] + e2e["unattributed_overhead_ms"], 3
                ),
                "consistent": e2e["sum_of_stages_ms"] <= e2e["pipeline_wall_ms"] + 1e-6,
            },
            "model_load_time_ms": round(model_load_ms, 3),
            "warmup_inference_time_ms": round(warmup_ms, 3),
            "total_pipeline_execution_time_ms": full_rec["total_time_ms"],
            "total_pipeline_execution_time_sec": full_rec["total_time_sec"],
            "total_including_cold_start_and_warmup_ms": cold_total_ms,
            "average_time_per_frame_ms": full_rec["avg_time_per_frame_ms"],
            "pipeline_fps": full_rec["fps"],
            "end_to_end_stages": e2e["stages"],
            "full_pipeline_record": full_rec,
            "separate_profiling": [populated_hm_profile],
            "components": all_records,
            "limitation_note": (
                "End-to-end run uses synthetic_test.mp4 (320x240, 0 real people), so its "
                "heatmap stage skips Gaussian blur and is excluded from FPS comparisons. "
                "Populated heatmap cost is profiled separately using 8 synthetic person boxes."
            ),
            "errors": errors,
        }

        json_path = self.save_json(report)
        csv_path = self.save_csv(all_records)
        report["json_path"] = str(json_path)
        report["csv_path"] = str(csv_path)
        report["graph_paths"] = graph_files
        return report


def main() -> int:
    """Command-line entry point for audited Stage 7 sequential benchmarking."""
    parser = argparse.ArgumentParser(
        description="Run audited Stage 7 sequential CPU performance benchmark."
    )
    parser.add_argument("--video", default="videos/synthetic_test.mp4")
    parser.add_argument("--frames-dir", default="data/extracted_frames")
    parser.add_argument("--model", default="models/yolov8n.pt")
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--conf", type=float, default=0.40)
    args = parser.parse_args()

    bench = SequentialBenchmark()
    try:
        report = bench.run_all(
            video_path=args.video,
            frames_dir=args.frames_dir,
            model_path=args.model,
            interval=args.interval,
            confidence_threshold=args.conf,
        )
        acct = report["accounting_check"]
        pop_hm = report["separate_profiling"][0]
        print("=== Stage 7 (Audited) Sequential Benchmark Complete ===")
        print(f"Processing mode             : {report['processing_mode']}")
        print(f"Frames benchmarked          : {report['num_frames']}")
        print(f"Model load (cold, separate) : {report['model_load_time_ms']} ms")
        print(f"Warm-up (separate)          : {report['warmup_inference_time_ms']} ms")
        print(f"Sum of E2E stages (1-8)     : {acct['sum_of_measured_stages_ms']} ms")
        print(f"Unattributed overhead       : {acct['unattributed_overhead_ms']} ms")
        print(f"Full E2E wall time (steady) : {acct['full_pipeline_wall_time_ms']} ms ({report['total_pipeline_execution_time_sec']} s)")
        print(f"Accounting consistent       : {acct['consistent']}")
        print(f"Full avg/frame (per-frame)  : {report['average_time_per_frame_ms']} ms/frame")
        print(f"Full pipeline FPS           : {report['pipeline_fps']} FPS")
        print(f"Total incl. load + warm-up  : {report['total_including_cold_start_and_warmup_ms']} ms")
        print(f"Separate synthetic heatmap  : {pop_hm['avg_time_per_frame_ms']} ms/frame ({pop_hm['fps']} FPS, 8 people)")
        print(f"\nSaved JSON : {report['json_path']}")
        print(f"Saved CSV  : {report['csv_path']}")
        print(f"Graphs     : {len(report['graph_paths'])} file(s)")
        for g in report["graph_paths"]:
            print(f"  - {g}")
        if report["errors"]:
            print("\nWarnings / Errors:")
            for err in report["errors"]:
                print(f"  - {err}")
        return 0
    except Exception as exc:
        print(f"Error during sequential benchmark: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
