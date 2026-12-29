"""Python-to-C++ bridge connecting Stages 3-6 with the C++17 OpenMPI processor.

Architecture (Stage 9 — Pure MPI only, NO OpenMP, NO Hybrid, NO Python threading):
1. Python extracts frames via Stage 3 ``VideoProcessor``.
2. Python runs CPU YOLO person detection via Stage 4 ``PersonDetector``.
3. Python writes frame detections to a whitespace-delimited text file and launches
   the compiled OpenMPI binary via ``mpirun -np <P> cpp/build/mpi_processor``.
4. Rank 0 broadcasts config (``MPI_Bcast``), distributes balanced workloads
   (``MPI_Scatterv``), each rank processes its assigned frames independently,
   and Rank 0 collects ordered results (``MPI_Gatherv``).
5. Python parses the returned JSON and renders outputs using Stage 6
   ``CrowdVisualizer``.

Compilation time is measured separately and never mixed with execution time.
"""

from __future__ import annotations

import argparse
import json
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


class MPIPipeline:
    """Integrates the existing Python pipeline with the C++17 OpenMPI module."""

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

        self.cpp_header = self.project_root / "cpp" / "include" / "mpi_processor.h"
        self.cpp_source = self.project_root / "cpp" / "src" / "mpi_processor.cpp"
        self.binary_path = self.project_root / "cpp" / "build" / "mpi_processor"

    def ensure_binary_built(self, force_rebuild: bool = False) -> Tuple[Path, float]:
        """Compile ``cpp/src/mpi_processor.cpp`` with ``mpic++`` if missing/stale.

        Returns:
            Tuple ``(binary_path, compile_time_ms)``. If no rebuild was needed,
            ``compile_time_ms`` is ``0.0``.
        """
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
                f"Failed to compile C++ OpenMPI processor:\n{proc.stderr.strip()}"
            )
        return self.binary_path, round(compile_ms, 3)

    def _serialize_input(self, frame_inputs: List[Dict[str, object]], input_path: Path) -> None:
        """Write frame inputs in the whitespace-delimited protocol."""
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

    def run_mpi_density(
        self,
        frame_inputs: List[Dict[str, object]],
        num_processes: int = 2,
        oversubscribe: bool = False,
    ) -> Dict[str, object]:
        """Run the compiled OpenMPI binary across ``num_processes`` ranks.

        Args:
            frame_inputs: List of frame dicts with ``filename``, ``image_width``,
                ``image_height``, and ``detections``.
            num_processes: MPI world size (must be >= 1).
            oversubscribe: Pass ``--oversubscribe`` if requested ranks exceed
                OpenMPI's physical-core slot count (e.g., 8 ranks on 4 cores).
        """
        if not isinstance(num_processes, int) or num_processes < 1:
            raise ValueError(f"num_processes must be an integer >= 1, got {num_processes!r}.")

        binary, _ = self.ensure_binary_built(force_rebuild=False)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            in_file = tmp_root / "mpi_input.txt"
            out_file = tmp_root / "mpi_output.json"

            bridge_start = time.perf_counter()
            self._serialize_input(frame_inputs, in_file)

            cmd = ["mpirun"]
            if oversubscribe:
                cmd.append("--oversubscribe")
            cmd.extend(["-np", str(num_processes), str(binary), str(in_file), str(out_file)])

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"MPI execution failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )

            payload = json.loads(out_file.read_text(encoding="utf-8"))
            bridge_ms = (time.perf_counter() - bridge_start) * 1000.0

        out_frames = payload.get("frames", [])
        if len(out_frames) != len(frame_inputs):
            raise RuntimeError(
                f"Frame count mismatch from MPI processor: "
                f"sent {len(frame_inputs)}, received {len(out_frames)}."
            )
        for i, (inp, out) in enumerate(zip(frame_inputs, out_frames)):
            expected_idx = int(inp.get("frame_index", i))
            if int(out.get("frame_index", -1)) != expected_idx:
                raise RuntimeError(
                    f"Frame order mismatch at position {i}: "
                    f"expected index {expected_idx}, got {out.get('frame_index')}."
                )

        payload["bridge_wall_time_ms"] = round(bridge_ms, 3)
        payload["oversubscribe_used"] = oversubscribe
        return payload

    def run_pipeline(
        self,
        video_path: str | Path = "videos/synthetic_test.mp4",
        output_root: str | Path = "data/mpi_results",
        num_processes: int = 2,
        interval: int = 15,
        confidence_threshold: float = 0.40,
        oversubscribe: bool = False,
        detector: Optional[PersonDetector] = None,
    ) -> Dict[str, object]:
        """Run the end-to-end pipeline using C++ OpenMPI for density calculation."""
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

        # Ensure binary is built BEFORE starting pipeline wall clock.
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

        # 3. Distributed C++ OpenMPI density estimation (Stage 9)
        mpi_payload = self.run_mpi_density(
            frame_inputs,
            num_processes=num_processes,
            oversubscribe=oversubscribe,
        )
        density_reports = mpi_payload["frames"]

        # Save density JSON reports in original frame order
        t_den_save = time.perf_counter()
        for frame_path, rep in zip(frame_files, density_reports):
            out_json = den_out / f"{frame_path.stem}_density.json"
            out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        density_save_ms = (time.perf_counter() - t_den_save) * 1000.0

        # 4. Visualization, heatmap, and image saving (Stage 6)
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
            + float(mpi_payload["bridge_wall_time_ms"])
            + density_save_ms
            + vis_wall_ms
        )
        overhead_ms = max(0.0, pipeline_wall_ms - sum_stages_ms)

        return {
            "processing_mode": "MPI",
            "video_source": v_path.name,
            "num_frames": len(frame_files),
            "total_people_detected": total_people,
            "compile_time_ms": compile_ms,
            "model_load_time_ms": round(model_load_ms, 3),
            "world_size": mpi_payload["world_size"],
            "total_frames_processed": mpi_payload["total_frames_processed"],
            "rank_stats": mpi_payload["rank_stats"],
            "mpi_bcast_time_ms": round(float(mpi_payload["mpi_bcast_time_ms"]), 6),
            "mpi_scatter_time_ms": round(float(mpi_payload["mpi_scatter_time_ms"]), 6),
            "mpi_compute_time_ms": round(float(mpi_payload["mpi_compute_time_ms"]), 6),
            "mpi_gather_time_ms": round(float(mpi_payload["mpi_gather_time_ms"]), 6),
            "mpi_comm_time_ms": round(float(mpi_payload["mpi_comm_time_ms"]), 6),
            "mpi_total_time_ms": round(float(mpi_payload["mpi_total_time_ms"]), 6),
            "mpi_bridge_wall_time_ms": mpi_payload["bridge_wall_time_ms"],
            "oversubscribe_used": oversubscribe,
            "timings_ms": {
                "video_open": round(video_open_ms, 3),
                "frame_extraction": round(extract_ms, 3),
                "yolo_detection_and_load": round(detect_wall_ms, 3),
                "mpi_density_bridge": mpi_payload["bridge_wall_time_ms"],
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
        description="Run the crowd monitoring pipeline with C++17 OpenMPI density estimation."
    )
    parser.add_argument("--video", default="videos/synthetic_test.mp4")
    parser.add_argument("--output-dir", default="data/mpi_results")
    parser.add_argument("--np", dest="num_processes", type=int, default=2)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--oversubscribe", action="store_true")
    args = parser.parse_args()

    pipeline = MPIPipeline()
    try:
        summary = pipeline.run_pipeline(
            video_path=args.video,
            output_root=args.output_dir,
            num_processes=args.num_processes,
            interval=args.interval,
            confidence_threshold=args.conf,
            oversubscribe=args.oversubscribe,
        )
        t = summary["timings_ms"]
        print("=== Stage 9 MPI Pipeline Complete ===")
        print(f"MPI world size          : {summary['world_size']}")
        print(f"Frames processed        : {summary['total_frames_processed']} / {summary['num_frames']}")
        print(f"Total people detected   : {summary['total_people_detected']}")
        print(f"MPI compute (ms)        : {summary['mpi_compute_time_ms']}")
        print(f"MPI comm (ms)           : {summary['mpi_comm_time_ms']}")
        print(f"MPI bridge wall (ms)    : {summary['mpi_bridge_wall_time_ms']}")
        print(f"Full pipeline wall (ms) : {t['full_pipeline_wall_clock']}")
        print("Per-rank distribution:")
        for rs in summary["rank_stats"]:
            print(
                f"  rank {rs['rank']}: assigned={rs['frames_assigned']}, "
                f"processed={rs['frames_processed']}, compute={rs['compute_time_ms']:.4f} ms"
            )
        print(f"Output directory        : {summary['output_root']}")
        return 0
    except Exception as exc:
        print(f"Error in MPI pipeline: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
