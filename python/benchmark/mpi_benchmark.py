"""Stage 9 benchmark comparing Stage 7 Sequential, Stage 8 OpenMP, and Stage 9 MPI.

Uses UNMODIFIED Stage 7 (`sequential_benchmark.json`) and Stage 8
(`openmp_benchmark.json`) results as reference baselines.

Benchmarks TWO clearly separated workloads (never mixed!):
A. **End-to-End Pipeline (6 frames from `synthetic_test.mp4`, 3 reps each):**
   Includes video input, frame extraction, CPU YOLO detection, Python-to-C++
   bridge, MPI init/comm/compute/gather, visualization, and file saving.
B. **Separate MPI Compute-Kernel Profile (5,000 synthetic frames x 25 people, 3 reps):**
   Measures pure distributed C++ density computation and MPI communication
   overhead without YOLO dominating the results.

Outputs:
- `results/benchmarks/mpi_benchmark.json`
- `results/benchmarks/mpi_benchmark.csv`
- `results/graphs/sequential_openmp_mpi_comparison.png`
- `results/graphs/mpi_process_comparison.png`
- `results/graphs/mpi_speedup.png`
- `results/graphs/mpi_efficiency.png`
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
from python.processing.mpi_pipeline import MPIPipeline  # noqa: E402


class MPIBenchmark:
    """Benchmarks OpenMPI process counts against Stage 7 and Stage 8 baselines."""

    def __init__(self, project_root: Optional[str | Path] = None) -> None:
        self.project_root = Path(project_root) if project_root else _PROJECT_ROOT
        self.benchmarks_dir = self.project_root / "results" / "benchmarks"
        self.graphs_dir = self.project_root / "results" / "graphs"
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = MPIPipeline(project_root=self.project_root)

    @staticmethod
    def calculate_speedup(baseline_time_ms: float, parallel_time_ms: float) -> float:
        """Speedup = Baseline Time / Parallel Time (safe for 0)."""
        if baseline_time_ms <= 0.0 or parallel_time_ms <= 0.0:
            return 0.0
        return baseline_time_ms / parallel_time_ms

    @staticmethod
    def calculate_efficiency(speedup: float, num_processes: int) -> float:
        """Parallel Efficiency (%) = (Speedup / Number of Processes) * 100."""
        if num_processes <= 0:
            return 0.0
        return (speedup / float(num_processes)) * 100.0

    def load_baselines(self) -> Dict[str, object]:
        """Load unmodified Stage 7 and Stage 8 benchmark JSONs."""
        seq_path = self.benchmarks_dir / "sequential_benchmark.json"
        omp_path = self.benchmarks_dir / "openmp_benchmark.json"
        if not seq_path.exists():
            raise FileNotFoundError(f"Stage 7 baseline missing: {seq_path}")
        if not omp_path.exists():
            raise FileNotFoundError(f"Stage 8 baseline missing: {omp_path}")
        return {
            "sequential": json.loads(seq_path.read_text(encoding="utf-8")),
            "openmp": json.loads(omp_path.read_text(encoding="utf-8")),
        }

    @staticmethod
    def _build_synthetic_kernel_frames(
        num_frames: int = 5000,
        people_per_frame: int = 25,
    ) -> List[Dict[str, object]]:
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
        process_counts: List[int],
        repetitions: int,
        baseline_seq_ms: float,
        best_omp_e2e_ms: float,
        video_path: str = "videos/synthetic_test.mp4",
        interval: int = 15,
        detector: Optional[PersonDetector] = None,
    ) -> List[Dict[str, object]]:
        results: List[Dict[str, object]] = []

        for np_count in process_counts:
            oversub = np_count > 4
            wall_times: List[float] = []
            bridge_times: List[float] = []
            comm_times: List[float] = []
            compute_times: List[float] = []
            mpi_total_times: List[float] = []
            num_frames = 0
            total_people = 0
            last_rank_stats: List[Dict[str, object]] = []
            last_timings: Dict[str, object] = {}

            with tempfile.TemporaryDirectory() as tmp_dir:
                for rep in range(repetitions):
                    run_out = Path(tmp_dir) / f"np{np_count}_r{rep}"
                    summary = self.pipeline.run_pipeline(
                        video_path=video_path,
                        output_root=run_out,
                        num_processes=np_count,
                        interval=interval,
                        oversubscribe=oversub,
                        detector=detector,
                    )
                    wall_times.append(float(summary["timings_ms"]["full_pipeline_wall_clock"]))
                    bridge_times.append(float(summary["mpi_bridge_wall_time_ms"]))
                    comm_times.append(float(summary["mpi_comm_time_ms"]))
                    compute_times.append(float(summary["mpi_compute_time_ms"]))
                    mpi_total_times.append(float(summary["mpi_total_time_ms"]))
                    num_frames = int(summary["num_frames"])
                    total_people = int(summary["total_people_detected"])
                    last_rank_stats = summary["rank_stats"]
                    last_timings = summary["timings_ms"]

            avg_wall = sum(wall_times) / len(wall_times)
            min_wall = min(wall_times)
            max_wall = max(wall_times)
            assert min_wall - 1e-9 <= avg_wall <= max_wall + 1e-9

            fps = (num_frames / (avg_wall / 1000.0)) if avg_wall > 0 else 0.0
            speedup_seq = self.calculate_speedup(baseline_seq_ms, avg_wall)
            efficiency = self.calculate_efficiency(speedup_seq, np_count)

            results.append(
                {
                    "scope": "end-to-end-pipeline",
                    "mode": f"MPI ({np_count} proc{'s' if np_count != 1 else ''})",
                    "world_size": np_count,
                    "oversubscribe_used": oversub,
                    "frames_processed": num_frames,
                    "repetitions": repetitions,
                    "avg_time_ms": round(avg_wall, 3),
                    "min_time_ms": round(min_wall, 3),
                    "max_time_ms": round(max_wall, 3),
                    "fps": round(fps, 2),
                    "speedup_vs_sequential": round(speedup_seq, 3),
                    "efficiency_percent": round(efficiency, 2),
                    "slower_than_sequential": avg_wall > baseline_seq_ms,
                    "slower_than_best_openmp": avg_wall > best_omp_e2e_ms,
                    "avg_mpi_bridge_ms": round(sum(bridge_times) / len(bridge_times), 3),
                    "avg_mpi_comm_ms": round(sum(comm_times) / len(comm_times), 6),
                    "avg_mpi_compute_ms": round(sum(compute_times) / len(compute_times), 6),
                    "avg_mpi_internal_total_ms": round(sum(mpi_total_times) / len(mpi_total_times), 6),
                    "total_people_detected": total_people,
                    "last_rank_stats": last_rank_stats,
                    "last_run_stage_timings_ms": last_timings,
                }
            )
        return results

    def run_kernel_scaling_profile(
        self,
        process_counts: List[int],
        repetitions: int = 3,
        num_frames: int = 5000,
        people_per_frame: int = 25,
    ) -> List[Dict[str, object]]:
        synth_frames = self._build_synthetic_kernel_frames(num_frames, people_per_frame)

        # Warm-up run
        _ = self.pipeline.run_mpi_density(synth_frames, num_processes=1)

        rows: List[Dict[str, object]] = []
        mpi_1p_compute_ms = 0.0
        mpi_1p_total_ms = 0.0

        for np_count in process_counts:
            oversub = np_count > 4
            compute_times: List[float] = []
            comm_times: List[float] = []
            total_times: List[float] = []
            bridge_times: List[float] = []
            last_rank_stats: List[Dict[str, object]] = []

            for _ in range(repetitions):
                payload = self.pipeline.run_mpi_density(
                    synth_frames,
                    num_processes=np_count,
                    oversubscribe=oversub,
                )
                compute_times.append(float(payload["mpi_compute_time_ms"]))
                comm_times.append(float(payload["mpi_comm_time_ms"]))
                total_times.append(float(payload["mpi_total_time_ms"]))
                bridge_times.append(float(payload["bridge_wall_time_ms"]))
                last_rank_stats = payload["rank_stats"]

            avg_comp = sum(compute_times) / len(compute_times)
            avg_comm = sum(comm_times) / len(comm_times)
            avg_tot = sum(total_times) / len(total_times)
            min_tot = min(total_times)
            max_tot = max(total_times)
            assert min_tot - 1e-9 <= avg_tot <= max_tot + 1e-9

            if np_count == 1:
                mpi_1p_compute_ms = avg_comp
                mpi_1p_total_ms = avg_tot

            sp_total = self.calculate_speedup(mpi_1p_total_ms, avg_tot)
            eff_total = self.calculate_efficiency(sp_total, np_count)
            sp_compute = self.calculate_speedup(mpi_1p_compute_ms, avg_comp)
            eff_compute = self.calculate_efficiency(sp_compute, np_count)
            fps = (num_frames / (avg_tot / 1000.0)) if avg_tot > 0 else 0.0

            rows.append(
                {
                    "scope": "separate-mpi-kernel-profile",
                    "mode": f"MPI Kernel ({np_count} proc{'s' if np_count != 1 else ''})",
                    "world_size": np_count,
                    "oversubscribe_used": oversub,
                    "frames_processed": num_frames,
                    "people_per_frame": people_per_frame,
                    "repetitions": repetitions,
                    "avg_time_ms": round(avg_tot, 3),
                    "min_time_ms": round(min_tot, 3),
                    "max_time_ms": round(max_tot, 3),
                    "avg_compute_time_ms": round(avg_comp, 3),
                    "avg_comm_time_ms": round(avg_comm, 3),
                    "comm_share_percent": round((avg_comm / avg_tot) * 100.0, 2) if avg_tot > 0 else 0.0,
                    "fps": round(fps, 1),
                    "speedup_vs_1p_total": round(sp_total, 3),
                    "efficiency_vs_1p_total_percent": round(eff_total, 2),
                    "speedup_vs_1p_compute": round(sp_compute, 3),
                    "efficiency_vs_1p_compute_percent": round(eff_compute, 2),
                    "avg_bridge_roundtrip_ms": round(sum(bridge_times) / len(bridge_times), 3),
                    "last_rank_stats": last_rank_stats,
                }
            )
        return rows

    def save_json(self, report: Dict[str, object], filename: str = "mpi_benchmark.json") -> Path:
        out = self.benchmarks_dir / filename
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return out

    def save_csv(
        self,
        seq_ms: float,
        seq_fps: float,
        seq_frames: int,
        omp_e2e_rows: List[Dict[str, object]],
        mpi_e2e_rows: List[Dict[str, object]],
        mpi_kernel_rows: List[Dict[str, object]],
        filename: str = "mpi_benchmark.csv",
    ) -> Path:
        out = self.benchmarks_dir / filename
        fieldnames = [
            "scope",
            "mode",
            "processes_or_threads",
            "frames_processed",
            "avg_time_ms",
            "min_time_ms",
            "max_time_ms",
            "comm_time_ms",
            "compute_time_ms",
            "fps",
            "speedup",
            "efficiency_percent",
        ]
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    "scope": "stage7-sequential-baseline",
                    "mode": "Sequential (Stage 7)",
                    "processes_or_threads": 1,
                    "frames_processed": seq_frames,
                    "avg_time_ms": round(seq_ms, 3),
                    "min_time_ms": round(seq_ms, 3),
                    "max_time_ms": round(seq_ms, 3),
                    "comm_time_ms": 0.0,
                    "compute_time_ms": "",
                    "fps": round(seq_fps, 2),
                    "speedup": 1.0,
                    "efficiency_percent": 100.0,
                }
            )
            for r in omp_e2e_rows:
                writer.writerow(
                    {
                        "scope": "stage8-openmp-baseline",
                        "mode": r["mode"],
                        "processes_or_threads": r["actual_threads_used"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "comm_time_ms": 0.0,
                        "compute_time_ms": r["avg_cpp_compute_ms"],
                        "fps": r["fps"],
                        "speedup": r["speedup_vs_sequential"],
                        "efficiency_percent": r["efficiency_percent"],
                    }
                )
            for r in mpi_e2e_rows:
                writer.writerow(
                    {
                        "scope": r["scope"],
                        "mode": r["mode"],
                        "processes_or_threads": r["world_size"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "comm_time_ms": r["avg_mpi_comm_ms"],
                        "compute_time_ms": r["avg_mpi_compute_ms"],
                        "fps": r["fps"],
                        "speedup": r["speedup_vs_sequential"],
                        "efficiency_percent": r["efficiency_percent"],
                    }
                )
            for r in mpi_kernel_rows:
                writer.writerow(
                    {
                        "scope": r["scope"],
                        "mode": r["mode"],
                        "processes_or_threads": r["world_size"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "comm_time_ms": r["avg_comm_time_ms"],
                        "compute_time_ms": r["avg_compute_time_ms"],
                        "fps": r["fps"],
                        "speedup": r["speedup_vs_1p_total"],
                        "efficiency_percent": r["efficiency_vs_1p_total_percent"],
                    }
                )
        return out

    def generate_graphs(
        self,
        seq_ms: float,
        best_omp_row: Dict[str, object],
        mpi_e2e_rows: List[Dict[str, object]],
        mpi_kernel_rows: List[Dict[str, object]],
    ) -> List[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        created: List[str] = []

        # Graph 1: Sequential vs OpenMP (best) vs MPI End-to-End (6 frames)
        labels_1 = [
            "Sequential\n(Stage 7)",
            f"OpenMP {best_omp_row['actual_threads_used']}T\n(Stage 8 best)",
        ] + [f"MPI\n{r['world_size']}P" for r in mpi_e2e_rows]
        vals_1 = [seq_ms, float(best_omp_row["avg_time_ms"])] + [
            float(r["avg_time_ms"]) for r in mpi_e2e_rows
        ]
        colors_1 = ["#1a365d", "#059669"] + ["#7c3aed" for _ in mpi_e2e_rows]

        fig, ax = plt.subplots(figsize=(10, 5.2))
        bars = ax.bar(labels_1, vals_1, color=colors_1)
        ax.set_ylabel("Average Wall-Clock Time (ms)")
        ax.set_title("Sequential vs OpenMP vs MPI — End-to-End Pipeline (6 Frames)")
        max_v1 = max(vals_1) if vals_1 else 1.0
        for bar, val in zip(bars, vals_1):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max_v1 * 0.02,
                f"{val:.1f} ms",
                ha="center",
                fontsize=8.5,
            )
        ax.set_ylim(0, max_v1 * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        g1 = self.graphs_dir / "sequential_openmp_mpi_comparison.png"
        fig.savefig(str(g1), dpi=130)
        plt.close(fig)
        created.append(str(g1))

        # Graph 2: MPI Process Comparison (E2E vs Separate Kernel Compute + Comm)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
        p_labels = [f"{r['world_size']}P" for r in mpi_e2e_rows]
        p_e2e = [float(r["avg_time_ms"]) for r in mpi_e2e_rows]
        b1 = ax1.bar(p_labels, p_e2e, color="#7c3aed")
        ax1.set_title("End-to-End Pipeline (6 Frames, YOLO-bound)")
        ax1.set_xlabel("MPI Processes")
        ax1.set_ylabel("Avg Wall Time (ms)")
        ax1.set_ylim(0, max(p_e2e) * 1.2)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(b1, p_e2e):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + max(p_e2e) * 0.02, f"{val:.1f}", ha="center", fontsize=8.5)

        k_labels = [f"{r['world_size']}P" for r in mpi_kernel_rows]
        k_comp = [float(r["avg_compute_time_ms"]) for r in mpi_kernel_rows]
        k_comm = [float(r["avg_comm_time_ms"]) for r in mpi_kernel_rows]
        ax2.bar(k_labels, k_comp, color="#059669", label="Compute (max rank)")
        ax2.bar(k_labels, k_comm, bottom=k_comp, color="#d97706", label="MPI Comm (Bcast/Scatterv/Gatherv)")
        ax2.set_title("Separate C++ Kernel (5,000 Frames × 25 People)")
        ax2.set_xlabel("MPI Processes")
        ax2.set_ylabel("Avg Time (ms)")
        k_tops = [c + m for c, m in zip(k_comp, k_comm)]
        ax2.set_ylim(0, max(k_tops) * 1.24 if k_tops else 1.0)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8)
        for i, top in enumerate(k_tops):
            ax2.text(i, top + max(k_tops) * 0.02, f"{top:.2f}", ha="center", fontsize=8.5)

        fig.suptitle("MPI Process Count Comparison — End-to-End vs Compute + Comm", fontsize=12)
        fig.tight_layout()
        g2 = self.graphs_dir / "mpi_process_comparison.png"
        fig.savefig(str(g2), dpi=130)
        plt.close(fig)
        created.append(str(g2))

        # Graph 3: MPI Speedup
        xs = [int(r["world_size"]) for r in mpi_kernel_rows]
        sp_e2e = [float(r["speedup_vs_sequential"]) for r in mpi_e2e_rows]
        sp_k_tot = [float(r["speedup_vs_1p_total"]) for r in mpi_kernel_rows]
        sp_k_comp = [float(r["speedup_vs_1p_compute"]) for r in mpi_kernel_rows]

        fig, ax = plt.subplots(figsize=(9.5, 5))
        ax.plot(xs, sp_k_comp, marker="o", linewidth=2, color="#059669", label="Kernel Compute-Only (vs 1P)")
        ax.plot(xs, sp_k_tot, marker="^", linewidth=2, color="#d97706", label="Kernel Total incl. MPI Comm (vs 1P)")
        ax.plot(xs, sp_e2e, marker="s", linewidth=2, color="#7c3aed", label="End-to-End Pipeline (vs Stage 7)")
        ax.axhline(1.0, linestyle="--", color="#64748b", label="Baseline (1.0×)")
        ax.set_xticks(xs)
        ax.set_xlabel("MPI Processes (world_size)")
        ax.set_ylabel("Speedup (×)")
        ax.set_title("MPI Speedup — End-to-End vs Kernel (Total & Compute-Only)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        g3 = self.graphs_dir / "mpi_speedup.png"
        fig.savefig(str(g3), dpi=130)
        plt.close(fig)
        created.append(str(g3))

        # Graph 4: MPI Parallel Efficiency (%)
        eff_e2e = [float(r["efficiency_percent"]) for r in mpi_e2e_rows]
        eff_k_tot = [float(r["efficiency_vs_1p_total_percent"]) for r in mpi_kernel_rows]
        eff_k_comp = [float(r["efficiency_vs_1p_compute_percent"]) for r in mpi_kernel_rows]

        fig, ax = plt.subplots(figsize=(9.5, 5))
        ax.plot(xs, eff_k_comp, marker="o", linewidth=2, color="#059669", label="Kernel Compute-Only")
        ax.plot(xs, eff_k_tot, marker="^", linewidth=2, color="#d97706", label="Kernel Total incl. MPI Comm")
        ax.plot(xs, eff_e2e, marker="s", linewidth=2, color="#7c3aed", label="End-to-End Pipeline (vs Stage 7)")
        ax.axhline(100.0, linestyle="--", color="#64748b", label="Ideal 100%")
        ax.set_xticks(xs)
        ax.set_xlabel("MPI Processes (world_size)")
        ax.set_ylabel("Parallel Efficiency (%)")
        ax.set_title("MPI Parallel Efficiency — (Speedup / Processes) × 100")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        g4 = self.graphs_dir / "mpi_efficiency.png"
        fig.savefig(str(g4), dpi=130)
        plt.close(fig)
        created.append(str(g4))

        return created

    def run_all(
        self,
        process_counts: Optional[List[int]] = None,
        repetitions: int = 3,
        kernel_frames: int = 5000,
        kernel_people: int = 25,
    ) -> Dict[str, object]:
        proc_list = process_counts if process_counts else [1, 2, 4, 8]

        # 1. Compile MPI binary separately (never included in runtime!)
        binary_path, compile_ms = self.pipeline.ensure_binary_built(force_rebuild=True)

        # 2. Load unmodified Stage 7 & Stage 8 baselines
        baselines = self.load_baselines()
        seq_base = baselines["sequential"]
        omp_base = baselines["openmp"]
        seq_ms = float(seq_base["total_pipeline_execution_time_ms"])
        seq_fps = float(seq_base["pipeline_fps"])
        seq_frames = int(seq_base["num_frames"])

        omp_e2e_rows = omp_base["end_to_end_openmp_results"]
        best_omp_row = min(omp_e2e_rows, key=lambda r: float(r["avg_time_ms"]))
        best_omp_e2e_ms = float(best_omp_row["avg_time_ms"])

        # 3. Load YOLO & warm up once (separated from steady state)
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

        # 4. End-to-end MPI sweep (same 6 frames as Stages 7 & 8)
        mpi_e2e_rows = self.run_end_to_end_sweep(
            process_counts=proc_list,
            repetitions=repetitions,
            baseline_seq_ms=seq_ms,
            best_omp_e2e_ms=best_omp_e2e_ms,
            detector=detector,
        )

        # 5. Separate synthetic MPI compute-kernel profile (5,000 x 25)
        mpi_kernel_rows = self.run_kernel_scaling_profile(
            process_counts=proc_list,
            repetitions=repetitions,
            num_frames=kernel_frames,
            people_per_frame=kernel_people,
        )

        graph_paths = self.generate_graphs(seq_ms, best_omp_row, mpi_e2e_rows, mpi_kernel_rows)

        report: Dict[str, object] = {
            "project_name": "Crowd Density Monitoring System Using Hybrid Parallel Computing",
            "stage": "Stage 9 — MPI Distributed Processing Benchmark",
            "benchmark_datetime_utc": datetime.now(timezone.utc).isoformat(),
            "processing_mode": "MPI",
            "binary_path": str(binary_path),
            "compile_time_ms": compile_ms,
            "process_counts_tested": proc_list,
            "repetitions": repetitions,
            "cold_start_separate": {
                "compile_time_ms": compile_ms,
                "model_load_time_ms": round(model_load_ms, 3),
                "warmup_inference_time_ms": round(warmup_ms, 3),
            },
            "stage7_sequential_baseline": {
                "source_file": "results/benchmarks/sequential_benchmark.json",
                "num_frames": seq_frames,
                "total_pipeline_time_ms": seq_ms,
                "fps": seq_fps,
            },
            "stage8_openmp_baseline": {
                "source_file": "results/benchmarks/openmp_benchmark.json",
                "best_end_to_end_mode": best_omp_row["mode"],
                "best_end_to_end_avg_ms": best_omp_e2e_ms,
                "end_to_end_rows": omp_e2e_rows,
            },
            "end_to_end_mpi_results": mpi_e2e_rows,
            "separate_mpi_kernel_profile": {
                "num_frames": kernel_frames,
                "people_per_frame": kernel_people,
                "total_detections": kernel_frames * kernel_people,
                "rows": mpi_kernel_rows,
            },
            "notes": (
                "Pure OpenMPI (no OpenMP, no hybrid). 8-process runs used --oversubscribe "
                "because the CPU has 4 physical cores (8 logical threads). Communication "
                "overhead (MPI_Bcast + MPI_Scatterv + MPI_Gatherv) is explicitly reported."
            ),
            "graph_paths": graph_paths,
        }

        json_path = self.save_json(report)
        csv_path = self.save_csv(
            seq_ms, seq_fps, seq_frames, omp_e2e_rows, mpi_e2e_rows, mpi_kernel_rows
        )
        report["json_path"] = str(json_path)
        report["csv_path"] = str(csv_path)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 9 MPI benchmark.")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--kernel-frames", type=int, default=5000)
    parser.add_argument("--kernel-people", type=int, default=25)
    args = parser.parse_args()

    bench = MPIBenchmark()
    try:
        report = bench.run_all(
            process_counts=[1, 2, 4, 8],
            repetitions=args.reps,
            kernel_frames=args.kernel_frames,
            kernel_people=args.kernel_people,
        )
        seq = report["stage7_sequential_baseline"]
        omp = report["stage8_openmp_baseline"]
        print("=== Stage 9 MPI Benchmark Complete ===")
        print(f"Compile time (separate) : {report['compile_time_ms']} ms")
        print(f"Stage 7 Sequential      : {seq['total_pipeline_time_ms']} ms ({seq['fps']} FPS)")
        print(f"Stage 8 OpenMP (best)   : {omp['best_end_to_end_avg_ms']} ms ({omp['best_end_to_end_mode']})")
        print("\nEnd-to-End MPI Pipeline (6 frames, avg of 3 reps):")
        for r in report["end_to_end_mpi_results"]:
            flag = " [SLOWER vs SEQ]" if r["slower_than_sequential"] else ""
            print(
                f"  {r['world_size']}P -> avg={r['avg_time_ms']} ms "
                f"(min={r['min_time_ms']}, max={r['max_time_ms']}), "
                f"speedup={r['speedup_vs_sequential']}x, eff={r['efficiency_percent']}%, "
                f"comm={r['avg_mpi_comm_ms']:.3f} ms{flag}"
            )
        kp = report["separate_mpi_kernel_profile"]
        print(f"\nSeparate MPI Kernel Profile ({kp['num_frames']} frames x {kp['people_per_frame']} people):")
        for r in kp["rows"]:
            print(
                f"  {r['world_size']}P -> total={r['avg_time_ms']} ms "
                f"(compute={r['avg_compute_time_ms']} ms, comm={r['avg_comm_time_ms']} ms, "
                f"comm_share={r['comm_share_percent']}%), "
                f"speedup_total={r['speedup_vs_1p_total']}x, speedup_compute={r['speedup_vs_1p_compute']}x"
            )
        print(f"\nSaved JSON : {report['json_path']}")
        print(f"Saved CSV  : {report['csv_path']}")
        print(f"Graphs     : {len(report['graph_paths'])} file(s)")
        return 0
    except Exception as exc:
        print(f"Error during MPI benchmark: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
