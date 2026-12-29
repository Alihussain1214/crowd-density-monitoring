"""Stage 8 benchmark comparing Stage 7 Sequential baseline vs C++17 OpenMP.

Compares:
- Stage 7 Sequential baseline (read unmodified from ``results/benchmarks/sequential_benchmark.json``)
- OpenMP with 1 thread
- OpenMP with 2 threads
- OpenMP with 4 threads
- OpenMP with maximum available threads (``omp_get_max_threads()``)

Benchmarks TWO clearly separated workloads (never mixed!):
1. **End-to-End Pipeline (6 frames from ``synthetic_test.mp4``, 3 reps each):**
   Same input video, interval, CPU YOLO model, and stages as Stage 7.
   Shows honest wall-clock timing, speedup, efficiency, and Amdahl's Law overhead.
2. **Separate C++ OpenMP Kernel Profile (5,000 synthetic frames x 25 people, 3 reps):**
   Measured strictly *inside* C++ via ``omp_get_wtime()`` with zero subprocess or
   YOLO overhead so multi-core scaling across threads is cleanly observable.

Outputs:
- ``results/benchmarks/openmp_benchmark.json``
- ``results/benchmarks/openmp_benchmark.csv``
- ``results/graphs/sequential_vs_openmp.png``
- ``results/graphs/openmp_thread_comparison.png``
- ``results/graphs/openmp_speedup.png``
- ``results/graphs/openmp_efficiency.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.detection.person_detector import PersonDetector  # noqa: E402
from python.processing.openmp_pipeline import OpenMPPipeline  # noqa: E402


class OpenMPBenchmark:
    """Benchmarks OpenMP thread configurations against the Stage 7 baseline."""

    def __init__(self, project_root: Optional[str | Path] = None) -> None:
        self.project_root = Path(project_root) if project_root else _PROJECT_ROOT
        self.benchmarks_dir = self.project_root / "results" / "benchmarks"
        self.graphs_dir = self.project_root / "results" / "graphs"
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = OpenMPPipeline(project_root=self.project_root)

    @staticmethod
    def calculate_speedup(sequential_time_ms: float, parallel_time_ms: float) -> float:
        """Speedup = Sequential Time / Parallel Time (safe for 0)."""
        if sequential_time_ms <= 0.0 or parallel_time_ms <= 0.0:
            return 0.0
        return sequential_time_ms / parallel_time_ms

    @staticmethod
    def calculate_efficiency(speedup: float, num_threads: int) -> float:
        """Parallel Efficiency (%) = (Speedup / Number of Threads) * 100."""
        if num_threads <= 0:
            return 0.0
        return (speedup / float(num_threads)) * 100.0

    def load_sequential_baseline(self) -> Dict[str, object]:
        """Load the unmodified Stage 7 sequential benchmark JSON."""
        baseline_path = self.benchmarks_dir / "sequential_benchmark.json"
        if not baseline_path.exists():
            raise FileNotFoundError(
                f"Stage 7 baseline not found: {baseline_path}. Run Stage 7 first."
            )
        return json.loads(baseline_path.read_text(encoding="utf-8"))

    @staticmethod
    def _build_synthetic_kernel_frames(
        num_frames: int = 5000,
        people_per_frame: int = 25,
    ) -> List[Dict[str, object]]:
        """Generate deterministic synthetic frame detections for kernel scaling."""
        frames: List[Dict[str, object]] = []
        for f in range(num_frames):
            dets: List[Dict[str, object]] = []
            for p in range(people_per_frame):
                x1 = float((p * 11 + f * 3) % 280)
                y1 = float((p * 17 + f * 5) % 180)
                dets.append(
                    {
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.85,
                        "bbox": {"x1": x1, "y1": y1, "x2": x1 + 25.0, "y2": y1 + 45.0},
                    }
                )
            frames.append(
                {
                    "frame_index": f,
                    "filename": f"synth_{f:06d}.jpg",
                    "image_width": 320,
                    "image_height": 240,
                    "detections": dets,
                }
            )
        return frames

    def run_end_to_end_sweep(
        self,
        thread_counts: List[int],
        repetitions: int,
        baseline_wall_ms: float,
        video_path: str = "videos/synthetic_test.mp4",
        interval: int = 15,
        detector: Optional[PersonDetector] = None,
    ) -> List[Dict[str, object]]:
        """Benchmark the 6-frame end-to-end pipeline across thread counts."""
        results: List[Dict[str, object]] = []

        for req_threads in thread_counts:
            wall_times: List[float] = []
            bridge_times: List[float] = []
            cpp_times: List[float] = []
            actual_threads_seen: List[int] = []
            max_avail = 1
            num_frames = 0
            total_people = 0
            last_timings: Dict[str, object] = {}

            with tempfile.TemporaryDirectory() as tmp_dir:
                for rep in range(repetitions):
                    run_out = Path(tmp_dir) / f"t{req_threads}_r{rep}"
                    summary = self.pipeline.run_pipeline(
                        video_path=video_path,
                        output_root=run_out,
                        num_threads=req_threads,
                        interval=interval,
                        detector=detector,
                    )
                    wall_times.append(float(summary["timings_ms"]["full_pipeline_wall_clock"]))
                    bridge_times.append(float(summary["openmp_bridge_wall_time_ms"]))
                    cpp_times.append(float(summary["openmp_compute_time_ms"]))
                    actual_threads_seen.append(int(summary["actual_threads_used"]))
                    max_avail = int(summary["max_threads_available"])
                    num_frames = int(summary["num_frames"])
                    total_people = int(summary["total_people_detected"])
                    last_timings = summary["timings_ms"]

            avg_wall = sum(wall_times) / len(wall_times)
            min_wall = min(wall_times)
            max_wall = max(wall_times)
            assert min_wall - 1e-9 <= avg_wall <= max_wall + 1e-9

            fps = (num_frames / (avg_wall / 1000.0)) if avg_wall > 0 else 0.0
            actual_t = actual_threads_seen[-1]
            speedup = self.calculate_speedup(baseline_wall_ms, avg_wall)
            efficiency = self.calculate_efficiency(speedup, actual_t)

            results.append(
                {
                    "scope": "end-to-end-pipeline",
                    "mode": f"OpenMP ({actual_t} thread{'s' if actual_t != 1 else ''})",
                    "requested_threads": req_threads,
                    "max_threads_available": max_avail,
                    "actual_threads_used": actual_t,
                    "frames_processed": num_frames,
                    "repetitions": repetitions,
                    "avg_time_ms": round(avg_wall, 3),
                    "min_time_ms": round(min_wall, 3),
                    "max_time_ms": round(max_wall, 3),
                    "fps": round(fps, 2),
                    "speedup_vs_sequential": round(speedup, 3),
                    "efficiency_percent": round(efficiency, 2),
                    "slower_than_sequential": avg_wall > baseline_wall_ms,
                    "avg_openmp_bridge_ms": round(sum(bridge_times) / len(bridge_times), 3),
                    "avg_cpp_compute_ms": round(sum(cpp_times) / len(cpp_times), 6),
                    "total_people_detected": total_people,
                    "last_run_stage_timings_ms": last_timings,
                }
            )
        return results

    def run_kernel_scaling_profile(
        self,
        thread_counts: List[int],
        repetitions: int = 3,
        num_frames: int = 5000,
        people_per_frame: int = 25,
    ) -> List[Dict[str, object]]:
        """Separate C++ OpenMP compute-kernel scaling test (no YOLO/subprocess)."""
        synth_frames = self._build_synthetic_kernel_frames(num_frames, people_per_frame)

        # Warm-up run
        _ = self.pipeline.run_openmp_density(synth_frames, num_threads=1)

        profile_rows: List[Dict[str, object]] = []
        baseline_1t_ms = 0.0

        for req_threads in thread_counts:
            cpp_times: List[float] = []
            bridge_times: List[float] = []
            actual_t = 1
            max_avail = 1

            for _ in range(repetitions):
                payload = self.pipeline.run_openmp_density(synth_frames, num_threads=req_threads)
                cpp_times.append(float(payload["compute_time_ms"]))
                bridge_times.append(float(payload["bridge_wall_time_ms"]))
                actual_t = int(payload["actual_threads_used"])
                max_avail = int(payload["max_threads_available"])

            avg_cpp = sum(cpp_times) / len(cpp_times)
            min_cpp = min(cpp_times)
            max_cpp = max(cpp_times)
            assert min_cpp - 1e-9 <= avg_cpp <= max_cpp + 1e-9

            if req_threads == 1:
                baseline_1t_ms = avg_cpp

            speedup = self.calculate_speedup(baseline_1t_ms, avg_cpp)
            efficiency = self.calculate_efficiency(speedup, actual_t)
            fps = (num_frames / (avg_cpp / 1000.0)) if avg_cpp > 0 else 0.0

            profile_rows.append(
                {
                    "scope": "separate-openmp-kernel-profile",
                    "mode": f"C++ Kernel ({actual_t} thread{'s' if actual_t != 1 else ''})",
                    "requested_threads": req_threads,
                    "max_threads_available": max_avail,
                    "actual_threads_used": actual_t,
                    "frames_processed": num_frames,
                    "people_per_frame": people_per_frame,
                    "repetitions": repetitions,
                    "avg_time_ms": round(avg_cpp, 3),
                    "min_time_ms": round(min_cpp, 3),
                    "max_time_ms": round(max_cpp, 3),
                    "fps": round(fps, 1),
                    "speedup_vs_1_thread": round(speedup, 3),
                    "efficiency_percent": round(efficiency, 2),
                    "avg_bridge_roundtrip_ms": round(sum(bridge_times) / len(bridge_times), 3),
                }
            )
        return profile_rows

    def save_json(self, report: Dict[str, object], filename: str = "openmp_benchmark.json") -> Path:
        out = self.benchmarks_dir / filename
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return out

    def save_csv(
        self,
        e2e_rows: List[Dict[str, object]],
        kernel_rows: List[Dict[str, object]],
        baseline_wall_ms: float,
        baseline_fps: float,
        baseline_frames: int,
        filename: str = "openmp_benchmark.csv",
    ) -> Path:
        out = self.benchmarks_dir / filename
        fieldnames = [
            "scope",
            "mode",
            "requested_threads",
            "actual_threads_used",
            "frames_processed",
            "avg_time_ms",
            "min_time_ms",
            "max_time_ms",
            "fps",
            "speedup",
            "efficiency_percent",
        ]
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            # Stage 7 sequential reference row
            writer.writerow(
                {
                    "scope": "stage7-sequential-baseline",
                    "mode": "Sequential (Stage 7)",
                    "requested_threads": 1,
                    "actual_threads_used": 1,
                    "frames_processed": baseline_frames,
                    "avg_time_ms": round(baseline_wall_ms, 3),
                    "min_time_ms": round(baseline_wall_ms, 3),
                    "max_time_ms": round(baseline_wall_ms, 3),
                    "fps": round(baseline_fps, 2),
                    "speedup": 1.0,
                    "efficiency_percent": 100.0,
                }
            )
            for r in e2e_rows:
                writer.writerow(
                    {
                        "scope": r["scope"],
                        "mode": r["mode"],
                        "requested_threads": r["requested_threads"],
                        "actual_threads_used": r["actual_threads_used"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "fps": r["fps"],
                        "speedup": r["speedup_vs_sequential"],
                        "efficiency_percent": r["efficiency_percent"],
                    }
                )
            for r in kernel_rows:
                writer.writerow(
                    {
                        "scope": r["scope"],
                        "mode": r["mode"],
                        "requested_threads": r["requested_threads"],
                        "actual_threads_used": r["actual_threads_used"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "fps": r["fps"],
                        "speedup": r["speedup_vs_1_thread"],
                        "efficiency_percent": r["efficiency_percent"],
                    }
                )
        return out

    def generate_graphs(
        self,
        baseline_wall_ms: float,
        e2e_rows: List[Dict[str, object]],
        kernel_rows: List[Dict[str, object]],
    ) -> List[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        created: List[str] = []

        # Graph 1: Sequential (Stage 7) vs OpenMP End-to-End (6 frames)
        labels_1 = ["Sequential\n(Stage 7)"] + [f"OpenMP\n{r['actual_threads_used']}T" for r in e2e_rows]
        vals_1 = [baseline_wall_ms] + [float(r["avg_time_ms"]) for r in e2e_rows]
        colors_1 = ["#1a365d"] + ["#2b6cb0" for _ in e2e_rows]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(labels_1, vals_1, color=colors_1)
        ax.set_ylabel("Average Wall-Clock Time (ms)")
        ax.set_title("Sequential (Stage 7) vs OpenMP — End-to-End Pipeline (6 Frames)")
        max_v1 = max(vals_1) if vals_1 else 1.0
        for bar, val in zip(bars, vals_1):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max_v1 * 0.02,
                f"{val:.1f} ms",
                ha="center",
                fontsize=9,
            )
        ax.set_ylim(0, max_v1 * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        p1 = self.graphs_dir / "sequential_vs_openmp.png"
        fig.savefig(str(p1), dpi=130)
        plt.close(fig)
        created.append(str(p1))

        # Graph 2: OpenMP thread comparison (E2E + Separate Kernel side-by-side)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        t_labels_e2e = [f"{r['actual_threads_used']}T" for r in e2e_rows]
        t_vals_e2e = [float(r["avg_time_ms"]) for r in e2e_rows]
        b1 = ax1.bar(t_labels_e2e, t_vals_e2e, color="#2b6cb0")
        ax1.set_title("End-to-End Pipeline (6 Frames, YOLO-bound)")
        ax1.set_xlabel("OpenMP Threads")
        ax1.set_ylabel("Avg Time (ms)")
        ax1.set_ylim(0, max(t_vals_e2e) * 1.2)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(b1, t_vals_e2e):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + max(t_vals_e2e) * 0.02, f"{val:.1f}", ha="center", fontsize=9)

        t_labels_k = [f"{r['actual_threads_used']}T" for r in kernel_rows]
        t_vals_k = [float(r["avg_time_ms"]) for r in kernel_rows]
        b2 = ax2.bar(t_labels_k, t_vals_k, color="#059669")
        ax2.set_title("Separate C++ Kernel (5,000 Frames × 25 People)")
        ax2.set_xlabel("OpenMP Threads")
        ax2.set_ylabel("Avg Compute Time (ms)")
        ax2.set_ylim(0, max(t_vals_k) * 1.2)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(b2, t_vals_k):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + max(t_vals_k) * 0.02, f"{val:.2f}", ha="center", fontsize=9)

        fig.suptitle("OpenMP Thread Comparison — End-to-End vs Compute Kernel", fontsize=12)
        fig.tight_layout()
        p2 = self.graphs_dir / "openmp_thread_comparison.png"
        fig.savefig(str(p2), dpi=130)
        plt.close(fig)
        created.append(str(p2))

        # Graph 3: Speedup (End-to-End vs C++ Kernel vs Ideal)
        x_threads = [int(r["actual_threads_used"]) for r in kernel_rows]
        e2e_sp = [float(r["speedup_vs_sequential"]) for r in e2e_rows]
        k_sp = [float(r["speedup_vs_1_thread"]) for r in kernel_rows]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(x_threads, k_sp, marker="o", linewidth=2, color="#059669", label="Separate C++ Kernel (5k×25)")
        ax.plot(x_threads, e2e_sp, marker="s", linewidth=2, color="#2b6cb0", label="End-to-End Pipeline (6 frames vs Stage 7)")
        ax.axhline(1.0, linestyle="--", color="#64748b", label="Baseline (1.0x)")
        ax.set_xticks(x_threads)
        ax.set_xlabel("Actual OpenMP Threads")
        ax.set_ylabel("Speedup (×)")
        ax.set_title("OpenMP Speedup — End-to-End vs Compute-Bound Kernel")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)
        fig.tight_layout()
        p3 = self.graphs_dir / "openmp_speedup.png"
        fig.savefig(str(p3), dpi=130)
        plt.close(fig)
        created.append(str(p3))

        # Graph 4: Parallel Efficiency (%)
        e2e_eff = [float(r["efficiency_percent"]) for r in e2e_rows]
        k_eff = [float(r["efficiency_percent"]) for r in kernel_rows]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(x_threads, k_eff, marker="o", linewidth=2, color="#059669", label="Separate C++ Kernel (5k×25)")
        ax.plot(x_threads, e2e_eff, marker="s", linewidth=2, color="#d97706", label="End-to-End Pipeline (6 frames vs Stage 7)")
        ax.axhline(100.0, linestyle="--", color="#64748b", label="Ideal 100%")
        ax.set_xticks(x_threads)
        ax.set_xlabel("Actual OpenMP Threads")
        ax.set_ylabel("Parallel Efficiency (%)")
        ax.set_title("OpenMP Parallel Efficiency — (Speedup / Threads) × 100")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)
        fig.tight_layout()
        p4 = self.graphs_dir / "openmp_efficiency.png"
        fig.savefig(str(p4), dpi=130)
        plt.close(fig)
        created.append(str(p4))

        return created

    def run_all(
        self,
        repetitions: int = 3,
        kernel_frames: int = 5000,
        kernel_people: int = 25,
    ) -> Dict[str, object]:
        # 1. Compile C++ OpenMP module separately (never counted in runtime)
        binary_path, compile_ms = self.pipeline.ensure_binary_built(force_rebuild=True)

        # 2. Detect max available threads from the compiled binary itself
        probe = self.pipeline.run_openmp_density([], num_threads=0)
        max_threads = int(probe["max_threads_available"])

        thread_counts = []
        for tc in (1, 2, 4, max_threads):
            if tc not in thread_counts and tc <= max_threads:
                thread_counts.append(tc)

        # 3. Load unmodified Stage 7 sequential baseline
        baseline = self.load_sequential_baseline()
        baseline_wall_ms = float(baseline["total_pipeline_execution_time_ms"])
        baseline_fps = float(baseline["pipeline_fps"])
        baseline_frames = int(baseline["num_frames"])

        # 4. Load YOLO model & warm up once (separated from steady state)
        detector = PersonDetector(
            model_path=self.project_root / "models" / "yolov8n.pt",
            confidence_threshold=0.40,
            device="cpu",
        )
        t_load = time.perf_counter()
        ok, msg = detector.load_model()
        model_load_ms = (time.perf_counter() - t_load) * 1000.0
        if not ok:
            raise RuntimeError(msg)

        ref_frame = self.project_root / "data" / "extracted_frames" / "frame_000001.jpg"
        t_warm = time.perf_counter()
        detector.detect_people(ref_frame, output_dir=None, save_annotated=False)
        warmup_ms = (time.perf_counter() - t_warm) * 1000.0

        # 5. End-to-end sweep (same 6 frames as Stage 7)
        e2e_rows = self.run_end_to_end_sweep(
            thread_counts=thread_counts,
            repetitions=repetitions,
            baseline_wall_ms=baseline_wall_ms,
            detector=detector,
        )

        # 6. Separate C++ OpenMP compute-kernel scaling profile
        kernel_rows = self.run_kernel_scaling_profile(
            thread_counts=thread_counts,
            repetitions=repetitions,
            num_frames=kernel_frames,
            people_per_frame=kernel_people,
        )

        graph_paths = self.generate_graphs(baseline_wall_ms, e2e_rows, kernel_rows)

        report: Dict[str, object] = {
            "project_name": "Crowd Density Monitoring System Using Hybrid Parallel Computing",
            "stage": "Stage 8 — OpenMP Parallel Processing Benchmark",
            "benchmark_datetime_utc": datetime.now(timezone.utc).isoformat(),
            "processing_mode": "OpenMP",
            "schedule": "static",
            "binary_path": str(binary_path),
            "compile_time_ms": compile_ms,
            "max_threads_available": max_threads,
            "thread_counts_tested": thread_counts,
            "repetitions": repetitions,
            "cold_start_separate": {
                "compile_time_ms": compile_ms,
                "model_load_time_ms": round(model_load_ms, 3),
                "warmup_inference_time_ms": round(warmup_ms, 3),
            },
            "stage7_sequential_baseline": {
                "source_file": "results/benchmarks/sequential_benchmark.json",
                "num_frames": baseline_frames,
                "total_pipeline_time_ms": baseline_wall_ms,
                "fps": baseline_fps,
            },
            "end_to_end_openmp_results": e2e_rows,
            "separate_openmp_kernel_profile": {
                "num_frames": kernel_frames,
                "people_per_frame": kernel_people,
                "total_detections": kernel_frames * kernel_people,
                "rows": kernel_rows,
            },
            "notes": (
                "On the small 6-frame end-to-end pipeline, CPU YOLO detection and C++ "
                "subprocess/file I/O dominate wall time (Amdahl's Law). The separate "
                "5,000-frame C++ kernel profile isolates pure OpenMP parallel scaling."
            ),
            "graph_paths": graph_paths,
        }

        json_path = self.save_json(report)
        csv_path = self.save_csv(e2e_rows, kernel_rows, baseline_wall_ms, baseline_fps, baseline_frames)
        report["json_path"] = str(json_path)
        report["csv_path"] = str(csv_path)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 8 OpenMP benchmark.")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--kernel-frames", type=int, default=5000)
    parser.add_argument("--kernel-people", type=int, default=25)
    args = parser.parse_args()

    bench = OpenMPBenchmark()
    try:
        report = bench.run_all(
            repetitions=args.reps,
            kernel_frames=args.kernel_frames,
            kernel_people=args.kernel_people,
        )
        base = report["stage7_sequential_baseline"]
        print("=== Stage 8 OpenMP Benchmark Complete ===")
        print(f"Compile time (separate) : {report['compile_time_ms']} ms")
        print(f"Max OpenMP threads      : {report['max_threads_available']}")
        print(f"Stage 7 Sequential      : {base['total_pipeline_time_ms']} ms ({base['fps']} FPS)")
        print("\nEnd-to-End Pipeline (6 frames, avg of 3 reps):")
        for r in report["end_to_end_openmp_results"]:
            flag = " [SLOWER]" if r["slower_than_sequential"] else ""
            print(
                f"  {r['actual_threads_used']}T -> avg={r['avg_time_ms']} ms "
                f"(min={r['min_time_ms']}, max={r['max_time_ms']}), "
                f"speedup={r['speedup_vs_sequential']}x, eff={r['efficiency_percent']}%{flag}"
            )
        kp = report["separate_openmp_kernel_profile"]
        print(f"\nSeparate C++ Kernel Profile ({kp['num_frames']} frames x {kp['people_per_frame']} people):")
        for r in kp["rows"]:
            print(
                f"  {r['actual_threads_used']}T -> avg={r['avg_time_ms']} ms "
                f"(min={r['min_time_ms']}, max={r['max_time_ms']}), "
                f"speedup={r['speedup_vs_1_thread']}x, eff={r['efficiency_percent']}%"
            )
        print(f"\nSaved JSON : {report['json_path']}")
        print(f"Saved CSV  : {report['csv_path']}")
        print(f"Graphs     : {len(report['graph_paths'])} file(s)")
        return 0
    except Exception as exc:
        print(f"Error during OpenMP benchmark: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
