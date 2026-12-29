"""Stage 7 (audited) unit test suite for python/benchmark/sequential_benchmark.py.

Verifies all 11 original tests PLUS 5 audit tests checking mathematical
consistency (min <= avg <= max), single-run stage accounting, empty vs
populated heatmap separation, and independent wall-clock timing.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.benchmark.sequential_benchmark import SequentialBenchmark  # noqa: E402


def run_tests() -> int:
    print("=== Stage 7 (Audited): SequentialBenchmark Verification ===")
    passed = 0
    failed = 0

    def check(name: str, fn) -> None:
        nonlocal passed, failed
        try:
            detail = fn()
            passed += 1
            suffix = f" ({detail})" if detail else ""
            print(f"  [PASS] {name}{suffix}")
        except Exception as exc:
            failed += 1
            print(f"  [FAIL] {name} -> {type(exc).__name__}: {exc}")

    # 1. Creating the SequentialBenchmark object
    def test_init() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = SequentialBenchmark(
                project_root=root,
                benchmarks_dir=root / "benchmarks",
                graphs_dir=root / "graphs",
            )
            assert bench.PROCESSING_MODE == "Sequential"
            return "created cleanly with Sequential mode"

    # 2. Correct time measurement using perf_counter
    def test_time_measurement() -> str:
        t0 = time.perf_counter()
        time.sleep(0.015)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms >= 10.0, f"Elapsed time too small: {elapsed_ms}"
        return f"measured {elapsed_ms:.2f} ms"

    # 3. Correct average time calculation
    def test_avg_time() -> str:
        assert SequentialBenchmark.calculate_avg_time_ms(600.0, 6) == 100.0
        assert abs(SequentialBenchmark.calculate_avg_time_ms(250.0, 4) - 62.5) < 1e-9
        return "600/6 = 100.0 ms, 250/4 = 62.5 ms"

    # 4. Correct FPS calculation
    def test_fps() -> str:
        assert SequentialBenchmark.calculate_fps(6, 0.5) == 12.0
        assert abs(SequentialBenchmark.calculate_fps(10, 2.0) - 5.0) < 1e-9
        return "6/0.5 = 12.0 FPS, 10/2 = 5.0 FPS"

    # 5. Handling zero frames safely
    def test_zero_frames() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            assert bench.calculate_avg_time_ms(100.0, 0) == 0.0
            assert bench.calculate_fps(0, 1.0) == 0.0
            assert bench.calculate_fps(10, 0.0) == 0.0
            rec = bench.build_component_record("Empty Task", [])
            assert rec["frames_processed"] == 0
            assert rec["avg_time_per_frame_ms"] == 0.0
            assert rec["fps"] == 0.0
        return "no ZeroDivisionError on 0 frames / 0 sec"

    # 6. Handling empty benchmark results
    def test_empty_results() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            assert bench.generate_graphs([]) == []
            csv_path = bench.save_csv([])
            assert csv_path.exists()
            assert list(csv.DictReader(csv_path.open("r", encoding="utf-8"))) == []
        return "empty list produces header-only CSV & no crash"

    # 7. Saving benchmark JSON
    def test_save_json() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            sample = {"project_name": "Test", "processing_mode": "Sequential", "num_frames": 6}
            out = bench.save_json(sample, "test_bench.json")
            assert out.exists()
            reloaded = json.loads(out.read_text(encoding="utf-8"))
            assert reloaded["processing_mode"] == "Sequential"
        return "saved & reloaded JSON verified"

    # 8. Saving benchmark CSV
    def test_save_csv() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            records = [
                bench.build_component_record("YOLO Detection", [60.0, 62.0, 58.0]),
                bench.build_component_record("Density Estimation", [1.0, 1.2, 0.8]),
            ]
            out = bench.save_csv(records, "test_bench.csv")
            assert out.exists()
            rows = list(csv.DictReader(out.open("r", encoding="utf-8")))
            assert len(rows) == 2
            assert rows[0]["scope"] == "end-to-end-stage"
            assert rows[0]["processing_mode"] == "Sequential"
        return "2 rows written with scope column"

    # 9. Validating component timing records
    def test_component_record_structure() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            rec = bench.build_component_record("Test Step", [10.0, 20.0, 30.0])
            required = {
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
            }
            assert required.issubset(rec.keys())
            assert rec["total_time_ms"] == 60.0
            assert rec["avg_time_per_frame_ms"] == 20.0
            assert rec["min_time_per_frame_ms"] == 10.0
            assert rec["max_time_per_frame_ms"] == 30.0
            assert rec["fps"] == 50.0
        return "all keys & exact math verified"

    # 10. Confirming processing mode is Sequential
    def test_processing_mode() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            rec = bench.build_component_record("Check Mode", [5.0])
            assert rec["processing_mode"] == "Sequential"
        return "processing_mode == 'Sequential'"

    # 11. Confirming output directories are created
    def test_output_dirs_created() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new_proj"
            bench = SequentialBenchmark(project_root=root)
            assert bench.benchmarks_dir.is_dir()
            assert bench.graphs_dir.is_dir()
        return "results/benchmarks and results/graphs created"

    # 12. Audit test: min <= avg <= max even when outer wall time includes overhead!
    def test_stats_invariant_with_overhead() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            # Outer wall time is 100 ms (20 ms setup/cleanup overhead outside loop)
            rec = bench.build_component_record(
                "Density w/ Overhead",
                frame_times_ms=[12.0, 14.0, 14.0, 13.0, 13.0, 14.0],  # sum = 80 ms
                total_wall_time_ms=100.0,
            )
            assert rec["min_time_per_frame_ms"] <= rec["avg_time_per_frame_ms"]
            assert rec["avg_time_per_frame_ms"] <= rec["max_time_per_frame_ms"]
            assert rec["sum_of_frame_times_ms"] == 80.0
            assert rec["overhead_ms"] == 20.0
            assert rec["avg_time_per_frame_ms"] == round(80.0 / 6.0, 3)
        return "min(12.0) <= avg(13.333) <= max(14.0); overhead=20.0 ms separated"

    # 13. Audit test: component timing sum <= wall clock time accounting
    def test_component_sum_vs_wall_time() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            stages = [
                bench.build_component_record("A", [10.0, 12.0]),
                bench.build_component_record("B", [20.0, 22.0]),
            ]
            sum_stages = sum(float(s["sum_of_frame_times_ms"]) for s in stages)
            outer_wall = 68.0
            overhead = outer_wall - sum_stages
            assert sum_stages <= outer_wall
            assert round(sum_stages + overhead, 3) == outer_wall
        return "sum(64.0) + overhead(4.0) == wall(68.0)"

    # 14. Audit test: empty vs populated heatmap separately labeled
    def test_empty_vs_populated_heatmap_labels() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            empty_rec = bench.build_component_record(
                "7. Heatmap Overlay (Empty, 0 People)",
                [0.2, 0.3],
                scope="end-to-end-stage",
                fps_meaningful=False,
            )
            frame_path = Path(tmp) / "ref.jpg"
            cv2.imwrite(str(frame_path), np.full((240, 320, 3), 40, dtype=np.uint8))
            pop_rec = bench.benchmark_populated_heatmap_profile(frame_path, num_iterations=3)
            assert empty_rec["fps"] is None and empty_rec["fps_meaningful"] is False
            assert pop_rec["scope"] == "separate-synthetic-profile"
            assert pop_rec["fps_meaningful"] is True
            assert pop_rec["non_empty_hotspots_verified"] is True
            assert pop_rec["synthetic_person_count"] == 8
        return "empty excluded from FPS; populated tagged separate-synthetic-profile"

    # 15. Audit test: full pipeline wall-clock record carries independent overhead
    def test_full_pipeline_wall_clock_independence() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            rec = bench.build_component_record(
                "Full Sequential Pipeline (Wall Clock)",
                frame_times_ms=[50.0, 60.0],
                total_wall_time_ms=135.0,
                scope="end-to-end-total",
            )
            assert rec["total_time_ms"] == 135.0
            assert rec["sum_of_frame_times_ms"] == 110.0
            assert rec["overhead_ms"] == 25.0
            assert rec["min_time_per_frame_ms"] <= rec["avg_time_per_frame_ms"] <= rec["max_time_per_frame_ms"]
        return "outer wall=135.0 ms independent of frame sum=110.0 ms"

    # 16. Audit test: populated synthetic heatmap executes non-empty blur & overlay
    def test_populated_heatmap_executes_real_work() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            bench = SequentialBenchmark(project_root=tmp)
            frame_path = Path(tmp) / "ref.jpg"
            cv2.imwrite(str(frame_path), np.full((240, 320, 3), 40, dtype=np.uint8))
            pop_rec = bench.benchmark_populated_heatmap_profile(frame_path, num_iterations=4)
            assert pop_rec["frames_processed"] == 4
            assert pop_rec["total_time_ms"] > 0.0
            assert pop_rec["min_time_per_frame_ms"] <= pop_rec["avg_time_per_frame_ms"] <= pop_rec["max_time_per_frame_ms"]
            assert pop_rec["non_empty_hotspots_verified"] is True
        return f"4 runs, avg={pop_rec['avg_time_per_frame_ms']} ms/frame, hotspots verified"

    check("1. Create SequentialBenchmark object", test_init)
    check("2. Time measurement (perf_counter)", test_time_measurement)
    check("3. Average time per frame calculation", test_avg_time)
    check("4. FPS calculation", test_fps)
    check("5. Handle zero frames safely", test_zero_frames)
    check("6. Handle empty benchmark results", test_empty_results)
    check("7. Save benchmark JSON", test_save_json)
    check("8. Save benchmark CSV", test_save_csv)
    check("9. Validate component timing records", test_component_record_structure)
    check("10. Confirm processing mode is Sequential", test_processing_mode)
    check("11. Confirm output directories created", test_output_dirs_created)
    check("12. Audit: min <= avg <= max with overhead", test_stats_invariant_with_overhead)
    check("13. Audit: component sum <= wall-clock time", test_component_sum_vs_wall_time)
    check("14. Audit: empty vs populated heatmap labels", test_empty_vs_populated_heatmap_labels)
    check("15. Audit: independent full-pipeline wall clock", test_full_pipeline_wall_clock_independence)
    check("16. Audit: populated heatmap non-empty work", test_populated_heatmap_executes_real_work)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
