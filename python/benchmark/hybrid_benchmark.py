"""Stage 10 benchmark comparing Sequential, OpenMP, MPI, and Hybrid MPI + OpenMP.

Reads UNMODIFIED baselines from:
- Stage 7: `results/benchmarks/sequential_benchmark.json`
- Stage 8: `results/benchmarks/openmp_benchmark.json`
- Stage 9: `results/benchmarks/mpi_benchmark.json`

Benchmarks TWO clearly separated workloads:
A. End-to-End Pipeline (6 frames, `synthetic_test.mp4`, 3 reps per config)
B. Separate Hybrid Compute-Kernel Profile (5,000 synthetic frames x 25 people, 3 reps)

Outputs:
- `results/benchmarks/hybrid_benchmark.json`
- `results/benchmarks/hybrid_benchmark.csv`
- `results/graphs/sequential_openmp_mpi_hybrid.png`
- `results/graphs/hybrid_configuration_comparison.png`
- `results/graphs/hybrid_speedup.png`
- `results/graphs/hybrid_efficiency.png`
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
from typing import Dict, List, Optional, Tuple

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from python.detection.person_detector import PersonDetector  # noqa: E402
from python.processing.hybrid_pipeline import HybridPipeline  # noqa: E402

# (mpi_processes, omp_threads_per_process)
DEFAULT_CONFIGS: List[Tuple[int, int]] = [
    (1, 1),
    (1, 2),
    (1, 4),
    (1, 8),  # max logical threads in 1 process
    (2, 2),
    (2, 4),
    (4, 1),
    (4, 2),
    (4, 4),  # 16 workers -> oversubscribed beyond 8 logical threads
]

LOGICAL_CORES = 8


class HybridBenchmark:
    """Benchmarks Hybrid MPI + OpenMP configs against Stages 7, 8, and 9."""

    def __init__(self, project_root: Optional[str | Path] = None) -> None:
        self.project_root = Path(project_root) if project_root else _PROJECT_ROOT
        self.benchmarks_dir = self.project_root / "results" / "benchmarks"
        self.graphs_dir = self.project_root / "results" / "graphs"
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = HybridPipeline(project_root=self.project_root)

    @staticmethod
    def calculate_speedup(baseline_ms: float, hybrid_ms: float) -> float:
        if baseline_ms <= 0.0 or hybrid_ms <= 0.0:
            return 0.0
        return baseline_ms / hybrid_ms

    @staticmethod
    def calculate_total_workers(mpi_procs: int, omp_threads: int) -> int:
        return mpi_procs * omp_threads

    @staticmethod
    def calculate_efficiency(speedup: float, total_workers: int) -> float:
        if total_workers <= 0:
            return 0.0
        return (speedup / float(total_workers)) * 100.0

    def load_baselines(self) -> Dict[str, object]:
        seq_p = self.benchmarks_dir / "sequential_benchmark.json"
        omp_p = self.benchmarks_dir / "openmp_benchmark.json"
        mpi_p = self.benchmarks_dir / "mpi_benchmark.json"
        for p in (seq_p, omp_p, mpi_p):
            if not p.exists():
                raise FileNotFoundError(f"Required baseline missing: {p}")
        return {
            "sequential": json.loads(seq_p.read_text(encoding="utf-8")),
            "openmp": json.loads(omp_p.read_text(encoding="utf-8")),
            "mpi": json.loads(mpi_p.read_text(encoding="utf-8")),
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
        configs: List[Tuple[int, int]],
        repetitions: int,
        seq_ms: float,
        best_omp_ms: float,
        best_mpi_ms: float,
        detector: PersonDetector,
        video_path: str = "videos/synthetic_test.mp4",
        interval: int = 15,
    ) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for np_count, omp_t in configs:
            total_workers_req = self.calculate_total_workers(np_count, omp_t)
            oversub_hw = total_workers_req > LOGICAL_CORES
            wall_times: List[float] = []
            bridge_times: List[float] = []
            comm_times: List[float] = []
            compute_times: List[float] = []
            mpi_thread_level = "unknown"
            actual_workers = 0
            num_frames = 0
            last_rank_stats: List[Dict[str, object]] = []

            with tempfile.TemporaryDirectory() as tmp_dir:
                for rep in range(repetitions):
                    run_out = Path(tmp_dir) / f"p{np_count}_t{omp_t}_r{rep}"
                    summary = self.pipeline.run_pipeline(
                        video_path=video_path,
                        output_root=run_out,
                        num_processes=np_count,
                        omp_threads=omp_t,
                        interval=interval,
                        oversubscribe=(np_count > 4),
                        detector=detector,
                    )
                    wall_times.append(float(summary["timings_ms"]["full_pipeline_wall_clock"]))
                    bridge_times.append(float(summary["hybrid_bridge_wall_time_ms"]))
                    comm_times.append(float(summary["mpi_comm_time_ms"]))
                    compute_times.append(float(summary["mpi_compute_time_ms"]))
                    actual_workers = int(summary["total_workers_actual"])
                    mpi_thread_level = str(summary["mpi_thread_level"])
                    num_frames = int(summary["num_frames"])
                    last_rank_stats = summary["rank_stats"]

            avg_wall = sum(wall_times) / len(wall_times)
            min_wall = min(wall_times)
            max_wall = max(wall_times)
            assert min_wall - 1e-9 <= avg_wall <= max_wall + 1e-9

            fps = (num_frames / (avg_wall / 1000.0)) if avg_wall > 0 else 0.0
            sp_seq = self.calculate_speedup(seq_ms, avg_wall)
            eff = self.calculate_efficiency(sp_seq, total_workers_req)
            sp_omp = self.calculate_speedup(best_omp_ms, avg_wall)
            sp_mpi = self.calculate_speedup(best_mpi_ms, avg_wall)

            rows.append(
                {
                    "scope": "end-to-end-pipeline",
                    "mode": f"Hybrid ({np_count}P×{omp_t}T)",
                    "mpi_processes": np_count,
                    "omp_threads_requested": omp_t,
                    "total_workers_requested": total_workers_req,
                    "total_workers_actual": actual_workers,
                    "exceeds_logical_cores": oversub_hw,
                    "mpi_thread_level": mpi_thread_level,
                    "frames_processed": num_frames,
                    "repetitions": repetitions,
                    "avg_time_ms": round(avg_wall, 3),
                    "min_time_ms": round(min_wall, 3),
                    "max_time_ms": round(max_wall, 3),
                    "fps": round(fps, 2),
                    "speedup_vs_sequential": round(sp_seq, 3),
                    "efficiency_percent": round(eff, 2),
                    "speedup_vs_best_openmp": round(sp_omp, 3),
                    "speedup_vs_best_mpi": round(sp_mpi, 3),
                    "slower_than_sequential": avg_wall > seq_ms,
                    "avg_bridge_ms": round(sum(bridge_times) / len(bridge_times), 3),
                    "avg_comm_ms": round(sum(comm_times) / len(comm_times), 6),
                    "avg_compute_ms": round(sum(compute_times) / len(compute_times), 6),
                    "last_rank_stats": last_rank_stats,
                }
            )
        return rows

    def run_kernel_scaling_profile(
        self,
        configs: List[Tuple[int, int]],
        repetitions: int = 3,
        num_frames: int = 5000,
        people_per_frame: int = 25,
    ) -> List[Dict[str, object]]:
        synth_frames = self._build_synthetic_kernel_frames(num_frames, people_per_frame)

        # Warm-up
        _ = self.pipeline.run_hybrid_density(synth_frames, num_processes=1, omp_threads=1)

        rows: List[Dict[str, object]] = []
        base_1x1_total_ms = 0.0
        base_1x1_compute_ms = 0.0

        for np_count, omp_t in configs:
            total_workers_req = self.calculate_total_workers(np_count, omp_t)
            oversub_hw = total_workers_req > LOGICAL_CORES
            tot_times: List[float] = []
            comp_times: List[float] = []
            comm_times: List[float] = []
            bridge_times: List[float] = []
            actual_workers = 0
            mpi_thread_level = "unknown"
            last_rank_stats: List[Dict[str, object]] = []

            for _ in range(repetitions):
                payload = self.pipeline.run_hybrid_density(
                    synth_frames,
                    num_processes=np_count,
                    omp_threads=omp_t,
                    oversubscribe=(np_count > 4),
                )
                tot_times.append(float(payload["hybrid_total_time_ms"]))
                comp_times.append(float(payload["mpi_compute_time_ms"]))
                comm_times.append(float(payload["mpi_comm_time_ms"]))
                bridge_times.append(float(payload["bridge_wall_time_ms"]))
                actual_workers = int(payload["total_workers_actual"])
                mpi_thread_level = str(payload["mpi_thread_level"])
                last_rank_stats = payload["rank_stats"]

            avg_tot = sum(tot_times) / len(tot_times)
            min_tot = min(tot_times)
            max_tot = max(tot_times)
            assert min_tot - 1e-9 <= avg_tot <= max_tot + 1e-9
            avg_comp = sum(comp_times) / len(comp_times)
            avg_comm = sum(comm_times) / len(comm_times)

            if np_count == 1 and omp_t == 1:
                base_1x1_total_ms = avg_tot
                base_1x1_compute_ms = avg_comp

            sp_tot = self.calculate_speedup(base_1x1_total_ms, avg_tot)
            eff_tot = self.calculate_efficiency(sp_tot, total_workers_req)
            sp_comp = self.calculate_speedup(base_1x1_compute_ms, avg_comp)
            eff_comp = self.calculate_efficiency(sp_comp, total_workers_req)
            fps = (num_frames / (avg_tot / 1000.0)) if avg_tot > 0 else 0.0

            rows.append(
                {
                    "scope": "separate-hybrid-kernel-profile",
                    "mode": f"Hybrid Kernel ({np_count}P×{omp_t}T)",
                    "mpi_processes": np_count,
                    "omp_threads_requested": omp_t,
                    "total_workers_requested": total_workers_req,
                    "total_workers_actual": actual_workers,
                    "exceeds_logical_cores": oversub_hw,
                    "mpi_thread_level": mpi_thread_level,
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
                    "speedup_vs_1x1_total": round(sp_tot, 3),
                    "efficiency_vs_1x1_total_percent": round(eff_tot, 2),
                    "speedup_vs_1x1_compute": round(sp_comp, 3),
                    "efficiency_vs_1x1_compute_percent": round(eff_comp, 2),
                    "avg_bridge_roundtrip_ms": round(sum(bridge_times) / len(bridge_times), 3),
                    "last_rank_stats": last_rank_stats,
                }
            )
        return rows

    def save_json(self, report: Dict[str, object], filename: str = "hybrid_benchmark.json") -> Path:
        out = self.benchmarks_dir / filename
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return out

    def save_csv(
        self,
        seq_ms: float,
        seq_fps: float,
        seq_frames: int,
        best_omp_row: Dict[str, object],
        best_mpi_row: Dict[str, object],
        e2e_rows: List[Dict[str, object]],
        kernel_rows: List[Dict[str, object]],
        filename: str = "hybrid_benchmark.csv",
    ) -> Path:
        out = self.benchmarks_dir / filename
        fieldnames = [
            "scope",
            "mode",
            "mpi_processes",
            "omp_threads",
            "total_workers",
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
                    "mpi_processes": 1,
                    "omp_threads": 1,
                    "total_workers": 1,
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
            writer.writerow(
                {
                    "scope": "stage8-openmp-best",
                    "mode": best_omp_row["mode"],
                    "mpi_processes": 1,
                    "omp_threads": best_omp_row["actual_threads_used"],
                    "total_workers": best_omp_row["actual_threads_used"],
                    "frames_processed": best_omp_row["frames_processed"],
                    "avg_time_ms": best_omp_row["avg_time_ms"],
                    "min_time_ms": best_omp_row["min_time_ms"],
                    "max_time_ms": best_omp_row["max_time_ms"],
                    "comm_time_ms": 0.0,
                    "compute_time_ms": best_omp_row["avg_cpp_compute_ms"],
                    "fps": best_omp_row["fps"],
                    "speedup": best_omp_row["speedup_vs_sequential"],
                    "efficiency_percent": best_omp_row["efficiency_percent"],
                }
            )
            writer.writerow(
                {
                    "scope": "stage9-mpi-best",
                    "mode": best_mpi_row["mode"],
                    "mpi_processes": best_mpi_row["world_size"],
                    "omp_threads": 1,
                    "total_workers": best_mpi_row["world_size"],
                    "frames_processed": best_mpi_row["frames_processed"],
                    "avg_time_ms": best_mpi_row["avg_time_ms"],
                    "min_time_ms": best_mpi_row["min_time_ms"],
                    "max_time_ms": best_mpi_row["max_time_ms"],
                    "comm_time_ms": best_mpi_row["avg_mpi_comm_ms"],
                    "compute_time_ms": best_mpi_row["avg_mpi_compute_ms"],
                    "fps": best_mpi_row["fps"],
                    "speedup": best_mpi_row["speedup_vs_sequential"],
                    "efficiency_percent": best_mpi_row["efficiency_percent"],
                }
            )
            for r in e2e_rows:
                writer.writerow(
                    {
                        "scope": r["scope"],
                        "mode": r["mode"],
                        "mpi_processes": r["mpi_processes"],
                        "omp_threads": r["omp_threads_requested"],
                        "total_workers": r["total_workers_requested"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "comm_time_ms": r["avg_comm_ms"],
                        "compute_time_ms": r["avg_compute_ms"],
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
                        "mpi_processes": r["mpi_processes"],
                        "omp_threads": r["omp_threads_requested"],
                        "total_workers": r["total_workers_requested"],
                        "frames_processed": r["frames_processed"],
                        "avg_time_ms": r["avg_time_ms"],
                        "min_time_ms": r["min_time_ms"],
                        "max_time_ms": r["max_time_ms"],
                        "comm_time_ms": r["avg_comm_time_ms"],
                        "compute_time_ms": r["avg_compute_time_ms"],
                        "fps": r["fps"],
                        "speedup": r["speedup_vs_1x1_total"],
                        "efficiency_percent": r["efficiency_vs_1x1_total_percent"],
                    }
                )
        return out

    def generate_graphs(
        self,
        seq_ms: float,
        best_omp_row: Dict[str, object],
        best_mpi_row: Dict[str, object],
        best_hyb_row: Dict[str, object],
        e2e_rows: List[Dict[str, object]],
        kernel_rows: List[Dict[str, object]],
    ) -> List[str]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        created: List[str] = []

        # Graph 1: Sequential vs OpenMP vs MPI vs Hybrid (End-to-End 6 frames)
        labels = [
            "Sequential\n(Stage 7)",
            f"OpenMP\n{best_omp_row['actual_threads_used']}T (S8)",
            f"MPI\n{best_mpi_row['world_size']}P (S9)",
            f"Hybrid\n{best_hyb_row['mpi_processes']}P×{best_hyb_row['omp_threads_requested']}T (S10)",
        ]
        vals = [
            seq_ms,
            float(best_omp_row["avg_time_ms"]),
            float(best_mpi_row["avg_time_ms"]),
            float(best_hyb_row["avg_time_ms"]),
        ]
        colors = ["#1a365d", "#059669", "#7c3aed", "#dc2626"]
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        bars = ax.bar(labels, vals, color=colors)
        ax.set_ylabel("Average Wall-Clock Time (ms)")
        ax.set_title("Sequential vs OpenMP vs MPI vs Hybrid — End-to-End (6 Frames)")
        max_v = max(vals) if vals else 1.0
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + max_v * 0.02, f"{val:.1f} ms", ha="center", fontsize=9)
        ax.set_ylim(0, max_v * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        g1 = self.graphs_dir / "sequential_openmp_mpi_hybrid.png"
        fig.savefig(str(g1), dpi=130)
        plt.close(fig)
        created.append(str(g1))

        # Graph 2: All Hybrid Configurations (E2E vs Kernel Compute + Comm)
        cfg_labels = [f"{r['mpi_processes']}P×{r['omp_threads_requested']}T" for r in e2e_rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
        e2e_vals = [float(r["avg_time_ms"]) for r in e2e_rows]
        b1 = ax1.bar(cfg_labels, e2e_vals, color="#dc2626")
        ax1.set_title("End-to-End Pipeline (6 Frames, YOLO-bound)")
        ax1.set_ylabel("Avg Wall Time (ms)")
        ax1.tick_params(axis="x", rotation=35)
        ax1.set_ylim(0, max(e2e_vals) * 1.2)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(b1, e2e_vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + max(e2e_vals) * 0.015, f"{val:.0f}", ha="center", fontsize=8)

        k_comp = [float(r["avg_compute_time_ms"]) for r in kernel_rows]
        k_comm = [float(r["avg_comm_time_ms"]) for r in kernel_rows]
        ax2.bar(cfg_labels, k_comp, color="#059669", label="OpenMP Compute (max rank)")
        ax2.bar(cfg_labels, k_comm, bottom=k_comp, color="#d97706", label="MPI Comm")
        ax2.set_title("Separate Kernel (5,000 Frames × 25 People)")
        ax2.set_ylabel("Avg Time (ms)")
        ax2.tick_params(axis="x", rotation=35)
        k_tops = [c + m for c, m in zip(k_comp, k_comm)]
        ax2.set_ylim(0, max(k_tops) * 1.22 if k_tops else 1.0)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8)
        for i, top in enumerate(k_tops):
            ax2.text(i, top + max(k_tops) * 0.015, f"{top:.1f}", ha="center", fontsize=8)

        fig.suptitle("Hybrid MPI + OpenMP Configuration Comparison", fontsize=12)
        fig.tight_layout()
        g2 = self.graphs_dir / "hybrid_configuration_comparison.png"
        fig.savefig(str(g2), dpi=130)
        plt.close(fig)
        created.append(str(g2))

        # Graph 3: Hybrid Speedup
        x_idx = list(range(len(cfg_labels)))
        sp_e2e = [float(r["speedup_vs_sequential"]) for r in e2e_rows]
        sp_k_tot = [float(r["speedup_vs_1x1_total"]) for r in kernel_rows]
        sp_k_comp = [float(r["speedup_vs_1x1_compute"]) for r in kernel_rows]

        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        ax.plot(x_idx, sp_k_comp, marker="o", linewidth=2, color="#059669", label="Kernel Compute-Only (vs 1P×1T)")
        ax.plot(x_idx, sp_k_tot, marker="^", linewidth=2, color="#d97706", label="Kernel Total incl. Comm (vs 1P×1T)")
        ax.plot(x_idx, sp_e2e, marker="s", linewidth=2, color="#dc2626", label="End-to-End Pipeline (vs Stage 7)")
        ax.axhline(1.0, linestyle="--", color="#64748b", label="Baseline (1.0×)")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(cfg_labels, rotation=25)
        ax.set_ylabel("Speedup (×)")
        ax.set_title("Hybrid MPI + OpenMP Speedup by Configuration")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        g3 = self.graphs_dir / "hybrid_speedup.png"
        fig.savefig(str(g3), dpi=130)
        plt.close(fig)
        created.append(str(g3))

        # Graph 4: Hybrid Parallel Efficiency (%)
        eff_e2e = [float(r["efficiency_percent"]) for r in e2e_rows]
        eff_k_tot = [float(r["efficiency_vs_1x1_total_percent"]) for r in kernel_rows]
        eff_k_comp = [float(r["efficiency_vs_1x1_compute_percent"]) for r in kernel_rows]

        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        ax.plot(x_idx, eff_k_comp, marker="o", linewidth=2, color="#059669", label="Kernel Compute-Only")
        ax.plot(x_idx, eff_k_tot, marker="^", linewidth=2, color="#d97706", label="Kernel Total incl. Comm")
        ax.plot(x_idx, eff_e2e, marker="s", linewidth=2, color="#dc2626", label="End-to-End Pipeline (vs Stage 7)")
        ax.axhline(100.0, linestyle="--", color="#64748b", label="Ideal 100%")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(cfg_labels, rotation=25)
        ax.set_ylabel("Hybrid Efficiency (%)")
        ax.set_title("Hybrid Efficiency — (Speedup / (MPI Procs × OMP Threads)) × 100")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        g4 = self.graphs_dir / "hybrid_efficiency.png"
        fig.savefig(str(g4), dpi=130)
        plt.close(fig)
        created.append(str(g4))

        return created

    def run_all(
        self,
        configs: Optional[List[Tuple[int, int]]] = None,
        repetitions: int = 3,
        kernel_frames: int = 5000,
        kernel_people: int = 25,
    ) -> Dict[str, object]:
        cfg_list = configs if configs else DEFAULT_CONFIGS

        binary_path, compile_ms = self.pipeline.ensure_binary_built(force_rebuild=True)

        baselines = self.load_baselines()
        seq_base = baselines["sequential"]
        omp_base = baselines["openmp"]
        mpi_base = baselines["mpi"]

        seq_ms = float(seq_base["total_pipeline_execution_time_ms"])
        seq_fps = float(seq_base["pipeline_fps"])
        seq_frames = int(seq_base["num_frames"])

        best_omp_row = min(omp_base["end_to_end_openmp_results"], key=lambda r: float(r["avg_time_ms"]))
        best_mpi_row = min(mpi_base["end_to_end_mpi_results"], key=lambda r: float(r["avg_time_ms"]))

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

        e2e_rows = self.run_end_to_end_sweep(
            configs=cfg_list,
            repetitions=repetitions,
            seq_ms=seq_ms,
            best_omp_ms=float(best_omp_row["avg_time_ms"]),
            best_mpi_ms=float(best_mpi_row["avg_time_ms"]),
            detector=detector,
        )
        kernel_rows = self.run_kernel_scaling_profile(
            configs=cfg_list,
            repetitions=repetitions,
            num_frames=kernel_frames,
            people_per_frame=kernel_people,
        )

        best_hyb_row = min(e2e_rows, key=lambda r: float(r["avg_time_ms"]))
        graph_paths = self.generate_graphs(
            seq_ms, best_omp_row, best_mpi_row, best_hyb_row, e2e_rows, kernel_rows
        )

        report: Dict[str, object] = {
            "project_name": "Crowd Density Monitoring System Using Hybrid Parallel Computing",
            "stage": "Stage 10 — Hybrid MPI + OpenMP Benchmark",
            "benchmark_datetime_utc": datetime.now(timezone.utc).isoformat(),
            "processing_mode": "Hybrid MPI+OpenMP",
            "mpi_thread_support_requested": "MPI_THREAD_FUNNELED",
            "omp_schedule": "static",
            "binary_path": str(binary_path),
            "compile_time_ms": compile_ms,
            "logical_cores_available": LOGICAL_CORES,
            "configurations_tested": [{"mpi_processes": p, "omp_threads": t} for p, t in cfg_list],
            "repetitions": repetitions,
            "cold_start_separate": {
                "compile_time_ms": compile_ms,
                "model_load_time_ms": round(model_load_ms, 3),
                "warmup_inference_time_ms": round(warmup_ms, 3),
            },
            "baselines": {
                "stage7_sequential_ms": seq_ms,
                "stage7_sequential_fps": seq_fps,
                "stage8_best_openmp": best_omp_row["mode"],
                "stage8_best_openmp_ms": best_omp_row["avg_time_ms"],
                "stage9_best_mpi": best_mpi_row["mode"],
                "stage9_best_mpi_ms": best_mpi_row["avg_time_ms"],
            },
            "best_end_to_end_hybrid": best_hyb_row["mode"],
            "end_to_end_hybrid_results": e2e_rows,
            "separate_hybrid_kernel_profile": {
                "num_frames": kernel_frames,
                "people_per_frame": kernel_people,
                "total_detections": kernel_frames * kernel_people,
                "rows": kernel_rows,
            },
            "notes": (
                "Host has 4 physical cores (8 logical threads). Configurations with "
                "total_workers > 8 (e.g., 4P×4T = 16) exceed available logical threads "
                "and incur oversubscription contention."
            ),
            "graph_paths": graph_paths,
        }

        json_path = self.save_json(report)
        csv_path = self.save_csv(
            seq_ms, seq_fps, seq_frames, best_omp_row, best_mpi_row, e2e_rows, kernel_rows
        )
        report["json_path"] = str(json_path)
        report["csv_path"] = str(csv_path)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 10 Hybrid MPI+OpenMP benchmark.")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--kernel-frames", type=int, default=5000)
    parser.add_argument("--kernel-people", type=int, default=25)
    args = parser.parse_args()

    bench = HybridBenchmark()
    try:
        report = bench.run_all(
            repetitions=args.reps,
            kernel_frames=args.kernel_frames,
            kernel_people=args.kernel_people,
        )
        b = report["baselines"]
        print("=== Stage 10 Hybrid MPI + OpenMP Benchmark Complete ===")
        print(f"Compile time (separate) : {report['compile_time_ms']} ms")
        print(f"Stage 7 Sequential      : {b['stage7_sequential_ms']} ms ({b['stage7_sequential_fps']} FPS)")
        print(f"Stage 8 OpenMP (best)   : {b['stage8_best_openmp_ms']} ms ({b['stage8_best_openmp']})")
        print(f"Stage 9 MPI (best)      : {b['stage9_best_mpi_ms']} ms ({b['stage9_best_mpi']})")
        print("\nEnd-to-End Hybrid Pipeline (6 frames, avg of 3 reps):")
        for r in report["end_to_end_hybrid_results"]:
            flags = []
            if r["exceeds_logical_cores"]:
                flags.append("OVERSUB")
            if r["slower_than_sequential"]:
                flags.append("SLOWER")
            tag = f" [{' '.join(flags)}]" if flags else ""
            print(
                f"  {r['mpi_processes']}P×{r['omp_threads_requested']}T (W={r['total_workers_requested']:>2}) -> "
                f"avg={r['avg_time_ms']} ms (min={r['min_time_ms']}, max={r['max_time_ms']}), "
                f"sp_seq={r['speedup_vs_sequential']}x, eff={r['efficiency_percent']}%, "
                f"comm={r['avg_comm_ms']:.3f} ms{tag}"
            )
        kp = report["separate_hybrid_kernel_profile"]
        print(f"\nSeparate Hybrid Kernel Profile ({kp['num_frames']} frames × {kp['people_per_frame']} people):")
        for r in kp["rows"]:
            flag = " [OVERSUB]" if r["exceeds_logical_cores"] else ""
            print(
                f"  {r['mpi_processes']}P×{r['omp_threads_requested']}T (W={r['total_workers_requested']:>2}) -> "
                f"total={r['avg_time_ms']} ms (compute={r['avg_compute_time_ms']} ms, comm={r['avg_comm_time_ms']} ms), "
                f"sp_tot={r['speedup_vs_1x1_total']}x, sp_comp={r['speedup_vs_1x1_compute']}x{flag}"
            )
        print(f"\nSaved JSON : {report['json_path']}")
        print(f"Saved CSV  : {report['csv_path']}")
        print(f"Graphs     : {len(report['graph_paths'])} file(s)")
        return 0
    except Exception as exc:
        print(f"Error during Hybrid benchmark: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
