"""Stage 9 Python test suite for MPIPipeline and MPIBenchmark."""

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

from python.benchmark.mpi_benchmark import MPIBenchmark  # noqa: E402
from python.processing.density_estimator import DensityEstimator  # noqa: E402
from python.processing.mpi_pipeline import MPIPipeline  # noqa: E402


def _make_person(x1: float, y1: float, x2: float, y2: float, conf: float = 0.88) -> dict:
    return {
        "class_id": 0,
        "class_name": "person",
        "confidence": conf,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _make_sample_frames(count: int = 17) -> list[dict]:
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
    print("=== Stage 9: Python MPIPipeline & Benchmark Verification ===")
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

    pipeline = MPIPipeline()
    binary_path, compile_ms = pipeline.ensure_binary_built(force_rebuild=False)
    print(f"[INFO] MPI binary: {binary_path} (compile_ms={compile_ms})")

    # 1. Binary & pipeline initialization
    def test_init() -> str:
        assert pipeline.rows == 2 and pipeline.columns == 2
        assert binary_path.exists()
        return binary_path.name

    # 2. Empty input
    def test_empty() -> str:
        res = pipeline.run_mpi_density([], num_processes=2)
        assert res["world_size"] == 2
        assert res["frames"] == []
        assert res["total_frames_processed"] == 0
        return "0 frames across 2 ranks cleanly"

    # 3. Single frame (more MPI ranks than frames!)
    def test_single_and_more_ranks() -> str:
        f = _make_sample_frames(1)
        f[0]["detections"] = [
            _make_person(10, 10, 50, 50),
            _make_person(60, 20, 100, 60),
            _make_person(200, 10, 240, 70),
            _make_person(20, 150, 60, 210),
        ]
        res = pipeline.run_mpi_density(f, num_processes=4)
        assert res["world_size"] == 4
        assert len(res["frames"]) == 1
        assert res["total_frames_processed"] == 1
        counts = [rs["frames_processed"] for rs in res["rank_stats"]]
        assert counts == [1, 0, 0, 0]
        assert res["frames"][0]["overall_density"] == 5.21
        assert res["frames"][0]["overall_level"] == "Medium"
        return "4 ranks on 1 frame -> [1, 0, 0, 0], overall=5.21 Medium"

    # 4. Unequal multiple frames + ordering + no duplicates
    def test_unequal_and_ordering() -> str:
        frames = _make_sample_frames(17)
        res = pipeline.run_mpi_density(frames, num_processes=4)
        assert res["total_frames_processed"] == 17
        assert [rs["frames_processed"] for rs in res["rank_stats"]] == [5, 4, 4, 4]
        for i, out in enumerate(res["frames"]):
            assert out["frame_index"] == i
            assert out["filename"] == f"frame_{i + 1:06d}.jpg"
            assert out["total_people"] == (i % 5)
        return "17 frames across 4 ranks -> [5, 4, 4, 4], order exact"

    # 5. Exact numerical match vs Stage 5 Python sequential
    def test_matches_stage5() -> str:
        frames = _make_sample_frames(14)
        py_est = DensityEstimator(rows=2, columns=2)
        mpi_res = pipeline.run_mpi_density(frames, num_processes=4)
        for inp, mf in zip(frames, mpi_res["frames"]):
            pf = py_est.estimate_density(
                inp["image_width"], inp["image_height"], inp["detections"]
            )
            assert mf["total_people"] == pf["total_people"]
            assert mf["overall_density"] == pf["overall_density"]
            assert mf["overall_level"] == pf["overall_level"]
            for rm, rp in zip(mf["regions"], pf["regions"]):
                assert rm["region_name"] == rp["region_name"]
                assert rm["people_count"] == rp["people_count"]
                assert rm["area_pixels"] == rp["area_pixels"]
                assert rm["normalized_density"] == rp["normalized_density"]
                assert rm["density_level"] == rp["density_level"]
        return "14 frames match Stage 5 Python exactly"

    # 6. 1P, 2P, 4P, and 8P execution checks
    def test_process_counts() -> str:
        frames = _make_sample_frames(6)
        parts = []
        for np_count in (1, 2, 4, 8):
            res = pipeline.run_mpi_density(
                frames, num_processes=np_count, oversubscribe=(np_count > 4)
            )
            assert res["world_size"] == np_count
            assert res["total_frames_processed"] == 6
            dist = [rs["frames_processed"] for rs in res["rank_stats"]]
            assert sum(dist) == 6
            parts.append(f"{np_count}P:{dist}")
        return "; ".join(parts)

    # 7. Invalid bounding box handling
    def test_invalid_bbox() -> str:
        bad = [
            {
                "frame_index": 0,
                "filename": "bad.jpg",
                "image_width": 320,
                "image_height": 240,
                "detections": [_make_person(100, 10, 40, 60)],
            }
        ]
        try:
            pipeline.run_mpi_density(bad, num_processes=2)
        except RuntimeError as exc:
            assert "Invalid bounding box" in str(exc)
            return "invalid bbox cleanly rejected across 2 ranks"
        raise AssertionError("Expected RuntimeError for inverted bbox")

    # 8. Invalid num_processes error handling
    def test_invalid_np() -> str:
        try:
            pipeline.run_mpi_density([], num_processes=0)
        except ValueError:
            return "num_processes=0 rejected cleanly"
        raise AssertionError("Expected ValueError for num_processes=0")

    # 9. Benchmark speedup & efficiency formulas
    def test_formulas() -> str:
        assert MPIBenchmark.calculate_speedup(800.0, 400.0) == 2.0
        assert MPIBenchmark.calculate_speedup(800.0, 1600.0) == 0.5
        assert MPIBenchmark.calculate_speedup(800.0, 0.0) == 0.0
        assert abs(MPIBenchmark.calculate_efficiency(2.0, 4) - 50.0) < 1e-9
        assert MPIBenchmark.calculate_efficiency(2.0, 0) == 0.0
        return "speedup & efficiency formulas verified"

    # 10. End-to-end MPIPipeline on synthetic_test.mp4
    def test_e2e_pipeline() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            summary = pipeline.run_pipeline(
                video_path="videos/synthetic_test.mp4",
                output_root=Path(tmp) / "mpi_out",
                num_processes=2,
                interval=15,
            )
            assert summary["processing_mode"] == "MPI"
            assert summary["world_size"] == 2
            assert summary["total_frames_processed"] == 6
            assert len(summary["density_reports"]) == 6
            t = summary["timings_ms"]
            assert t["sum_of_stages"] <= t["full_pipeline_wall_clock"] + 1e-6
        return "6 frames processed via 2 MPI processes"

    # 11. Benchmark JSON & CSV outputs
    def test_benchmark_outputs() -> str:
        jpath = PROJECT_ROOT / "results" / "benchmarks" / "mpi_benchmark.json"
        cpath = PROJECT_ROOT / "results" / "benchmarks" / "mpi_benchmark.csv"
        if not jpath.exists() or not cpath.exists():
            raise AssertionError("mpi_benchmark.json/csv missing — run mpi_benchmark.py first")
        data = json.loads(jpath.read_text(encoding="utf-8"))
        assert data["processing_mode"] == "MPI"
        assert len(data["end_to_end_mpi_results"]) == 4
        rows = list(csv.DictReader(cpath.open("r", encoding="utf-8")))
        assert len(rows) >= 13
        return f"JSON & CSV valid ({len(rows)} rows)"

    check("1. MPI binary initialization", test_init)
    check("2. Empty input handled safely", test_empty)
    check("3. Single frame & ranks > frames", test_single_and_more_ranks)
    check("4. Unequal 17 frames & order preserved", test_unequal_and_ordering)
    check("5. Exact match vs Stage 5 Python", test_matches_stage5)
    check("6. 1P / 2P / 4P / 8P execution & counts", test_process_counts)
    check("7. Invalid bbox rejected cleanly", test_invalid_bbox)
    check("8. Invalid process count rejected", test_invalid_np)
    check("9. Speedup & efficiency formulas", test_formulas)
    check("10. End-to-end MPIPipeline on synthetic_test.mp4", test_e2e_pipeline)
    check("11. MPI benchmark JSON & CSV validity", test_benchmark_outputs)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
