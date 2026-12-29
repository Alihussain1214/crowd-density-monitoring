"""Stage 8 Python test suite for OpenMPPipeline and OpenMPBenchmark."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.benchmark.openmp_benchmark import OpenMPBenchmark  # noqa: E402
from python.processing.density_estimator import DensityEstimator  # noqa: E402
from python.processing.openmp_pipeline import OpenMPPipeline  # noqa: E402


def _make_person(x1: float, y1: float, x2: float, y2: float, conf: float = 0.88) -> dict:
    return {
        "class_id": 0,
        "class_name": "person",
        "confidence": conf,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _make_sample_frames(count: int = 10) -> list[dict]:
    frames = []
    for i in range(count):
        dets = [
            _make_person(10, 10, 50, 50),
            _make_person(60, 20, 100, 60),
            _make_person(200, 10, 240, 70),
            _make_person(20, 150, 60, 210),
        ][: (i % 5)]
        frames.append(
            {
                "frame_index": i,
                "filename": f"frame_{i + 1:06d}.jpg",
                "image_width": 320,
                "image_height": 240,
                "detections": dets,
            }
        )
    return frames


def run_tests() -> int:
    print("=== Stage 8: Python OpenMPPipeline & Benchmark Verification ===")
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

    pipeline = OpenMPPipeline()
    binary_path, compile_ms = pipeline.ensure_binary_built(force_rebuild=False)
    print(f"[INFO] OpenMP binary: {binary_path} (compile_ms={compile_ms})")

    # 1. Processor initializes & binary works
    def test_init() -> str:
        assert pipeline.rows == 2 and pipeline.columns == 2
        assert binary_path.exists()
        return f"binary ready ({binary_path.name})"

    # 2. Empty input handled safely
    def test_empty_input() -> str:
        res = pipeline.run_openmp_density([], num_threads=2)
        assert res["frames"] == []
        assert res["actual_threads_used"] == 0
        return "0 frames returned cleanly"

    # 3. Single frame processed correctly
    def test_single_frame() -> str:
        f = {
            "frame_index": 7,
            "filename": "single.jpg",
            "image_width": 320,
            "image_height": 240,
            "detections": [
                _make_person(10, 10, 50, 50),
                _make_person(60, 20, 100, 60),
                _make_person(200, 10, 240, 70),
                _make_person(20, 150, 60, 210),
            ],
        }
        res = pipeline.run_openmp_density([f], num_threads=1)
        out = res["frames"][0]
        assert out["frame_index"] == 7
        assert out["total_people"] == 4
        assert out["overall_density"] == 5.21
        assert out["overall_level"] == "Medium"
        assert out["regions"][0]["normalized_density"] == 10.42
        return "4 people -> overall 5.21 Medium, TL 10.42 Medium"

    # 4 & 5. Multiple frames & frame order preserved
    def test_multiple_frames_order() -> str:
        frames = _make_sample_frames(50)
        res = pipeline.run_openmp_density(frames, num_threads=4)
        out_frames = res["frames"]
        assert len(out_frames) == 50
        for i, out in enumerate(out_frames):
            assert out["frame_index"] == i
            assert out["filename"] == f"frame_{i + 1:06d}.jpg"
            assert out["total_people"] == (i % 5)
        return "50 frames exact order & counts preserved"

    # 6. Exact numerical match with Stage 5 sequential DensityEstimator
    def test_matches_stage5_sequential() -> str:
        frames = _make_sample_frames(20)
        py_est = DensityEstimator(rows=2, columns=2)
        omp_res = pipeline.run_openmp_density(frames, num_threads=4)
        for inp, omp_f in zip(frames, omp_res["frames"]):
            py_f = py_est.estimate_density(
                inp["image_width"], inp["image_height"], inp["detections"]
            )
            assert omp_f["total_people"] == py_f["total_people"]
            assert omp_f["overall_density"] == py_f["overall_density"]
            assert omp_f["overall_level"] == py_f["overall_level"]
            for r_omp, r_py in zip(omp_f["regions"], py_f["regions"]):
                assert r_omp["region_name"] == r_py["region_name"]
                assert r_omp["people_count"] == r_py["people_count"]
                assert r_omp["area_pixels"] == r_py["area_pixels"]
                assert r_omp["normalized_density"] == r_py["normalized_density"]
                assert r_omp["density_level"] == r_py["density_level"]
        return "20 frames match Stage 5 Python output exactly"

    # 7-10. Thread counts: 1, 2, 4, max
    def test_thread_sweep() -> str:
        frames = _make_sample_frames(200)
        probe = pipeline.run_openmp_density([], num_threads=0)
        max_t = int(probe["max_threads_available"])
        summary_parts = []
        for tc in (1, 2, 4, max_t):
            res = pipeline.run_openmp_density(frames, num_threads=tc)
            assert res["actual_threads_used"] >= 1
            assert len(res["frames"]) == 200
            total_p = sum(f["total_people"] for f in res["frames"])
            assert total_p == sum(i % 5 for i in range(200))
            summary_parts.append(f"{tc}T->{res['actual_threads_used']}")
        return ", ".join(summary_parts)

    # 11. Invalid input rejected safely
    def test_invalid_input() -> str:
        bad_frame = {
            "frame_index": 0,
            "filename": "bad.jpg",
            "image_width": -100,
            "image_height": 240,
            "detections": [],
        }
        try:
            pipeline.run_openmp_density([bad_frame], num_threads=2)
        except RuntimeError as exc:
            assert "Invalid image dimensions" in str(exc)
            return "invalid dimensions rejected with clear error"
        raise AssertionError("Expected RuntimeError for invalid frame dimensions")

    # 12. Speedup and efficiency formula checks
    def test_speedup_efficiency_math() -> str:
        assert OpenMPBenchmark.calculate_speedup(100.0, 50.0) == 2.0
        assert OpenMPBenchmark.calculate_speedup(100.0, 200.0) == 0.5
        assert OpenMPBenchmark.calculate_speedup(100.0, 0.0) == 0.0
        assert abs(OpenMPBenchmark.calculate_efficiency(2.0, 4) - 50.0) < 1e-9
        assert abs(OpenMPBenchmark.calculate_efficiency(3.2, 4) - 80.0) < 1e-9
        assert OpenMPBenchmark.calculate_efficiency(2.0, 0) == 0.0
        return "speedup & efficiency formulas verified"

    # 13. Full OpenMP pipeline execution on synthetic_test.mp4
    def test_end_to_end_pipeline() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            summary = pipeline.run_pipeline(
                video_path="videos/synthetic_test.mp4",
                output_root=Path(tmp) / "omp_out",
                num_threads=2,
                interval=15,
            )
            assert summary["num_frames"] == 6
            assert summary["processing_mode"] == "OpenMP"
            assert summary["actual_threads_used"] >= 1
            assert len(summary["density_reports"]) == 6
            t = summary["timings_ms"]
            assert t["sum_of_stages"] <= t["full_pipeline_wall_clock"] + 1e-6
        return f"6 frames processed (actual_threads={summary['actual_threads_used']})"

    # 14. Benchmark JSON & CSV outputs (run after openmp_benchmark.py)
    def test_benchmark_outputs_if_present() -> str:
        jpath = PROJECT_ROOT / "results" / "benchmarks" / "openmp_benchmark.json"
        cpath = PROJECT_ROOT / "results" / "benchmarks" / "openmp_benchmark.csv"
        if not jpath.exists() or not cpath.exists():
            raise AssertionError("openmp_benchmark.json/csv missing — run openmp_benchmark.py first")
        data = json.loads(jpath.read_text(encoding="utf-8"))
        assert data["processing_mode"] == "OpenMP"
        assert len(data["end_to_end_openmp_results"]) >= 3
        rows = list(csv.DictReader(cpath.open("r", encoding="utf-8")))
        assert len(rows) >= 5
        return f"JSON & CSV valid ({len(rows)} CSV rows)"

    check("1. OpenMP processor initialization & binary", test_init)
    check("2. Empty input handled safely", test_empty_input)
    check("3. Single frame density calculation", test_single_frame)
    check("4. Multiple frames & exact order preservation", test_multiple_frames_order)
    check("5. Exact match vs Stage 5 Python DensityEstimator", test_matches_stage5_sequential)
    check("6. Thread counts (1, 2, 4, max) & integrity", test_thread_sweep)
    check("7. Invalid input rejected safely", test_invalid_input)
    check("8. Speedup & efficiency formula accuracy", test_speedup_efficiency_math)
    check("9. End-to-end OpenMPPipeline on synthetic_test.mp4", test_end_to_end_pipeline)
    check("10. OpenMP benchmark JSON & CSV validity", test_benchmark_outputs_if_present)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
