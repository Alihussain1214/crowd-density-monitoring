"""Python-to-C++ bridge for Stage 10 Hybrid MPI + OpenMP crowd density processing.

Two-level parallel architecture (NO Python multiprocessing or threading):
1. Python extracts frames (Stage 3 ``VideoProcessor``) and detects people on CPU
   (Stage 4 ``PersonDetector``).
2. Python launches the compiled Hybrid binary via ``mpirun -np <P>`` with
   ``OMP_NUM_THREADS=<T>`` set explicitly.
3. Level 1 (MPI): Main thread distributes balanced frame batches across ranks
   with ``MPI_Bcast`` and ``MPI_Scatterv``.
4. Level 2 (OpenMP): Each rank processes its assigned frames in parallel using
   ``#pragma omp parallel for schedule(static)``.
5. Main thread gathers ordered results via ``MPI_Gatherv`` and writes JSON.
6. Python renders visualizations and heatmaps via Stage 6 ``CrowdVisualizer``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.detection.person_detector import PersonDetector  # noqa: E402
from python.processing.crowd_visualizer import CrowdVisualizer  # noqa: E402
from python.processing.density_estimator import DEFAULT_THRESHOLDS  # noqa: E402
from python.processing.video_processor import VideoProcessor  # noqa: E402


class HybridPipeline:
    """Integrates Stages 3-6 with the C++17 Hybrid MPI + OpenMP processor."""

    def __init__(
        self,
        project_root: Optional[str | Path] = None,
        rows: int = 2,
        columns: int = 2,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root else _PROJECT_ROOT
        self.rows = rows
        self.columns = columns
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds is not None:
            self.thresholds.update(thresholds)

        self.cpp_header = self.project_root / "cpp" / "include" / "hybrid_processor.h"
        self.cpp_source = self.project_root / "cpp" / "src" / "hybrid_processor.cpp"
        self.binary_path = self.project_root / "cpp" / "build" / "hybrid_processor"

    def ensure_binary_built(self, force_rebuild: bool = False) -> Tuple[Path, float]:
        """Compile ``cpp/src/hybrid_processor.cpp`` with ``mpic++ -fopenmp``."""
        needs_build = force_rebuild or not self.binary_path.exists()
        if not needs_build:
            bin_mtime = self.binary_path.stat().st_mtime
            if self.cpp_source.stat().st_mtime > bin_mtime or self.cpp_header.stat().st_mtime > bin_mtime:
                needs_build = True

        if not needs_build:
            return self.binary_path, 0.0

        self.binary_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "mpic++",
            "-std=c++17",
            "-O2",
            "-fopenmp",
            "-I",
            str(self.cpp_header.parent),
            str(self.cpp_source),
            "-o",
            str(self.binary_path),
        ]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        compile_ms = (time.perf_counter() - t0) * 1000.0

        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile C++ Hybrid MPI+OpenMP processor:\n{proc.stderr.strip()}"
            )
        return self.binary_path, round(compile_ms, 3)

    def _serialize_input(self, frame_inputs: List[Dict[str, object]], input_path: Path) -> None:
        lines: List[str] = [
            f"{self.rows} {self.columns} "
            f"{self.thresholds['medium_min']} "
            f"{self.thresholds['high_min']} "
            f"{self.thresholds['critical_min']}",
            str(len(frame_inputs)),
        ]
        for idx, frame in enumerate(frame_inputs):
            frame_index = int(frame.get("frame_index", idx))
            filename = str(frame.get("filename", f"frame_{idx + 1:06d}.jpg")).replace(" ", "_")
            width = int(frame.get("image_width", 0))
            height = int(frame.get("image_height", 0))
            detections = frame.get("detections", [])
            if not isinstance(detections, list):
                raise ValueError(f"Frame '{filename}' detections must be a list.")

            lines.append(f"FRAME {frame_index} {filename} {width} {height} {len(detections)}")
            for det in detections:
                class_id = int(det.get("class_id", 0))
                class_name = str(det.get("class_name", "person")).replace(" ", "_") or "person"
                confidence = float(det.get("confidence", 0.0))
                bbox = det.get("bbox", {})
                x1 = float(bbox["x1"])
                y1 = float(bbox["y1"])
                x2 = float(bbox["x2"])
                y2 = float(bbox["y2"])
                lines.append(
                    f"DET {class_id} {class_name} {confidence:.6f} "
                    f"{x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}"
                )
        input_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_hybrid_density(
        self,
        frame_inputs: List[Dict[str, object]],
        num_processes: int = 2,
        omp_threads: int = 2,
        oversubscribe: bool = False,
    ) -> Dict[str, object]:
        """Run the compiled Hybrid MPI + OpenMP binary on a batch of frames."""
        if not isinstance(num_processes, int) or num_processes < 1:
            raise ValueError(f"num_processes must be an integer >= 1, got {num_processes!r}.")
        if not isinstance(omp_threads, int) or omp_threads < 0:
            raise ValueError(f"omp_threads must be an integer >= 0, got {omp_threads!r}.")

        binary, _ = self.ensure_binary_built(force_rebuild=False)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            in_file = tmp_root / "hybrid_input.txt"
            out_file = tmp_root / "hybrid_output.json"

            bridge_start = time.perf_counter()
            self._serialize_input(frame_inputs, in_file)

            env = os.environ.copy()
            if omp_threads > 0:
                env["OMP_NUM_THREADS"] = str(omp_threads)
                # Forward OMP_NUM_THREADS explicitly across OpenMPI ranks.
                env_flags = ["-x", "OMP_NUM_THREADS"]
            else:
                env.pop("OMP_NUM_THREADS", None)
                env_flags = []

            cmd = ["mpirun"]
            if oversubscribe:
                cmd.append("--oversubscribe")
            cmd.extend(env_flags)
            cmd.extend(
                ["-np", str(num_processes), str(binary), str(in_file), str(out_file), str(omp_threads)]
            )

            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Hybrid MPI+OpenMP execution failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )

            payload = json.loads(out_file.read_text(encoding="utf-8"))
            bridge_ms = (time.perf_counter() - bridge_start) * 1000.0

        out_frames = payload.get("frames", [])
        if len(out_frames) != len(frame_inputs):
            raise RuntimeError(
                f"Frame count mismatch: sent {len(frame_inputs)}, received {len(out_frames)}."
            )
        for i, (inp, out) in enumerate(zip(frame_inputs, out_frames)):
            expected_idx = int(inp.get("frame_index", i))
            if int(out.get("frame_index", -1)) != expected_idx:
                raise RuntimeError(
                    f"Frame order mismatch at position {i}: "
                    f"expected {expected_idx}, got {out.get('frame_index')}."
                )

        payload["bridge_wall_time_ms"] = round(bridge_ms, 3)
        payload["oversubscribe_used"] = oversubscribe
        return payload

    def run_pipeline(
        self,
        video_path: str | Path = "videos/synthetic_test.mp4",
        output_root: str | Path = "data/hybrid_results",
        num_processes: int = 2,
        omp_threads: int = 2,
        interval: int = 15,
        confidence_threshold: float = 0.40,
        oversubscribe: bool = False,
        detector: Optional[PersonDetector] = None,
    ) -> Dict[str, object]:
        """Run the end-to-end pipeline using Hybrid MPI + OpenMP for density."""
        v_path = (
            self.project_root / video_path
            if not Path(video_path).is_absolute()
            else Path(video_path)
        )
        out_base = (
            self.project_root / output_root
            if not Path(output_root).is_absolute()
            else Path(output_root)
        )
        frames_out = out_base / "frames"
        det_out = out_base / "detections"
        den_out = out_base / "density"
        vis_out = out_base / "visualizations"
        hm_out = out_base / "heatmaps"
        for d in (frames_out, det_out, den_out, vis_out, hm_out):
            d.mkdir(parents=True, exist_ok=True)

        _, compile_ms = self.ensure_binary_built(force_rebuild=False)

        model_load_ms = 0.0
        if detector is None:
            detector = PersonDetector(
                model_path=self.project_root / "models" / "yolov8n.pt",
                confidence_threshold=confidence_threshold,
                device="cpu",
            )
            t_load = time.perf_counter()
            ok, msg = detector.load_model()
            model_load_ms = (time.perf_counter() - t_load) * 1000.0
            if not ok:
                raise RuntimeError(msg)

        visualizer = CrowdVisualizer()
        total_people = 0

        pipeline_start = time.perf_counter()

        # 1. Extract frames sequentially (Stage 3)
        t_open = time.perf_counter()
        processor = VideoProcessor()
        ok, msg = processor.load_video(v_path)
        video_open_ms = (time.perf_counter() - t_open) * 1000.0
        if not ok:
            processor.release()
            raise RuntimeError(msg)

        t_extract = time.perf_counter()
        extracted_count = processor.extract_frames(output_dir=frames_out, interval=interval)
        extract_ms = (time.perf_counter() - t_extract) * 1000.0
        processor.release()

        frame_files = sorted(frames_out.glob("*.jpg"))
        if len(frame_files) != extracted_count:
            raise RuntimeError(
                f"Expected {extracted_count} extracted frames, found {len(frame_files)}."
            )

        # 2. CPU YOLO person detection (Stage 4)
        frame_inputs: List[Dict[str, object]] = []
        loaded_images: List[Tuple[Path, object]] = []
        t_det_start = time.perf_counter()
        for idx, frame_path in enumerate(frame_files):
            det_res = detector.detect_people(
                image_path=frame_path,
                output_dir=det_out,
                save_annotated=True,
            )
            total_people += int(det_res["person_count"])
            img = visualizer.load_image(frame_path)
            h, w = img.shape[:2]
            loaded_images.append((frame_path, img))
            frame_inputs.append(
                {
                    "frame_index": idx,
                    "filename": frame_path.name,
                    "image_width": int(w),
                    "image_height": int(h),
                    "detections": det_res["detections"],
                }
            )
        detect_wall_ms = (time.perf_counter() - t_det_start) * 1000.0

        # 3. Hybrid MPI + OpenMP density estimation (Stage 10)
        hybrid_payload = self.run_hybrid_density(
            frame_inputs,
            num_processes=num_processes,
            omp_threads=omp_threads,
            oversubscribe=oversubscribe,
        )
        density_reports = hybrid_payload["frames"]

        t_den_save = time.perf_counter()
        for frame_path, rep in zip(frame_files, density_reports):
            (den_out / f"{frame_path.stem}_density.json").write_text(
                json.dumps(rep, indent=2), encoding="utf-8"
            )
        density_save_ms = (time.perf_counter() - t_den_save) * 1000.0

        # 4. Visualization, heatmap, and saving (Stage 6)
        t_vis_start = time.perf_counter()
        for (frame_path, img), frame_inp, rep in zip(loaded_images, frame_inputs, density_reports):
            h, w = img.shape[:2]
            grid_img = visualizer.draw_density_grid(img, rep)
            raw_hm = visualizer.generate_heatmap(h, w, frame_inp["detections"])
            hm_img = visualizer.overlay_heatmap(img, raw_hm)
            visualizer.save_visualization(grid_img, vis_out / f"{frame_path.stem}_visualized.jpg")
            visualizer.save_heatmap(hm_img, hm_out / f"{frame_path.stem}_heatmap.jpg")
        vis_wall_ms = (time.perf_counter() - t_vis_start) * 1000.0

        pipeline_wall_ms = (time.perf_counter() - pipeline_start) * 1000.0
        sum_stages_ms = (
            video_open_ms
            + extract_ms
            + detect_wall_ms
            + float(hybrid_payload["bridge_wall_time_ms"])
            + density_save_ms
            + vis_wall_ms
        )
        overhead_ms = max(0.0, pipeline_wall_ms - sum_stages_ms)

        return {
            "processing_mode": "Hybrid MPI+OpenMP",
            "video_source": v_path.name,
            "num_frames": len(frame_files),
            "total_people_detected": total_people,
            "compile_time_ms": compile_ms,
            "model_load_time_ms": round(model_load_ms, 3),
            "world_size": hybrid_payload["world_size"],
            "requested_omp_threads": hybrid_payload["requested_omp_threads"],
            "total_workers_requested": hybrid_payload["total_workers_requested"],
            "total_workers_actual": hybrid_payload["total_workers_actual"],
            "mpi_thread_level": hybrid_payload["mpi_thread_level"],
            "omp_schedule": hybrid_payload["omp_schedule"],
            "total_frames_processed": hybrid_payload["total_frames_processed"],
            "rank_stats": hybrid_payload["rank_stats"],
            "mpi_bcast_time_ms": round(float(hybrid_payload["mpi_bcast_time_ms"]), 6),
            "mpi_scatter_time_ms": round(float(hybrid_payload["mpi_scatter_time_ms"]), 6),
            "mpi_compute_time_ms": round(float(hybrid_payload["mpi_compute_time_ms"]), 6),
            "mpi_gather_time_ms": round(float(hybrid_payload["mpi_gather_time_ms"]), 6),
            "mpi_comm_time_ms": round(float(hybrid_payload["mpi_comm_time_ms"]), 6),
            "hybrid_total_time_ms": round(float(hybrid_payload["hybrid_total_time_ms"]), 6),
            "hybrid_bridge_wall_time_ms": hybrid_payload["bridge_wall_time_ms"],
            "timings_ms": {
                "video_open": round(video_open_ms, 3),
                "frame_extraction": round(extract_ms, 3),
                "yolo_detection_and_load": round(detect_wall_ms, 3),
                "hybrid_density_bridge": hybrid_payload["bridge_wall_time_ms"],
                "density_json_save": round(density_save_ms, 3),
                "visualization_heatmap_save": round(vis_wall_ms, 3),
                "sum_of_stages": round(sum_stages_ms, 3),
                "unattributed_overhead": round(overhead_ms, 3),
                "full_pipeline_wall_clock": round(pipeline_wall_ms, 3),
            },
            "output_root": str(out_base),
            "density_reports": density_reports,
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the crowd monitoring pipeline with Hybrid MPI + OpenMP."
    )
    parser.add_argument("--video", default="videos/synthetic_test.mp4")
    parser.add_argument("--output-dir", default="data/hybrid_results")
    parser.add_argument("--np", dest="num_processes", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--oversubscribe", action="store_true")
    args = parser.parse_args()

    pipeline = HybridPipeline()
    try:
        summary = pipeline.run_pipeline(
            video_path=args.video,
            output_root=args.output_dir,
            num_processes=args.num_processes,
            omp_threads=args.threads,
            interval=args.interval,
            confidence_threshold=args.conf,
            oversubscribe=args.oversubscribe,
        )
        t = summary["timings_ms"]
        print("=== Stage 10 Hybrid MPI + OpenMP Pipeline Complete ===")
        print(f"MPI thread support      : {summary['mpi_thread_level']}")
        print(f"Config                  : {summary['world_size']}P x {summary['requested_omp_threads']}T (total workers actual={summary['total_workers_actual']})")
        print(f"Frames processed        : {summary['total_frames_processed']} / {summary['num_frames']}")
        print(f"Total people detected   : {summary['total_people_detected']}")
        print(f"Hybrid compute (ms)     : {summary['mpi_compute_time_ms']}")
        print(f"MPI comm (ms)           : {summary['mpi_comm_time_ms']}")
        print(f"Hybrid bridge wall (ms) : {summary['hybrid_bridge_wall_time_ms']}")
        print(f"Full pipeline wall (ms) : {t['full_pipeline_wall_clock']}")
        print("Per-rank distribution:")
        for rs in summary["rank_stats"]:
            print(
                f"  rank {rs['rank']}: assigned={rs['frames_assigned']}, "
                f"processed={rs['frames_processed']}, "
                f"omp_actual={rs['actual_omp_threads']}/{rs['requested_omp_threads']}, "
                f"compute={rs['compute_time_ms']:.4f} ms"
            )
        print(f"Output directory        : {summary['output_root']}")
        return 0
    except Exception as exc:
        print(f"Error in Hybrid pipeline: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
