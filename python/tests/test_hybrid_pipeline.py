"""Stage 10 Python test suite for HybridPipeline and HybridBenchmark."""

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

from python.benchmark.hybrid_benchmark import HybridBenchmark  # noqa: E402
from python.processing.density_estimator import DensityEstimator  # noqa: E402
from python.processing.hybrid_pipeline import HybridPipeline  # noqa: E402


def _make_person(x1: float, y1: float, x2: float, y2: float, conf: float = 0.88) -> dict:
    return {
        "class_id": 0,
        "class_name": "person",
        "confidence": conf,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _make_sample_frames(count: int = 25) -> list[dict]:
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
    print("=== Stage 10: Python HybridPipeline & Benchmark Verification ===")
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

    pipeline = HybridPipeline()
    binary_path, compile_ms = pipeline.ensure_binary_built(force_rebuild=False)
    print(f"[INFO] Hybrid binary: {binary_path} (compile_ms={compile_ms})")

    # 1. Binary & pipeline initialization
    def test_init() -> str:
        assert pipeline.rows == 2 and pipeline.columns == 2
        assert binary_path.exists()
        return binary_path.name

    # 2. Empty input
    def test_empty() -> str:
        res = pipeline.run_hybrid_density([], num_processes=2, omp_threads=2)
        assert res["world_size"] == 2
        assert res["frames"] == []
        assert res["total_frames_processed"] == 0
        assert res["mpi_thread_level"] in (
            "MPI_THREAD_FUNNELED",
            "MPI_THREAD_SERIALIZED",
            "MPI_THREAD_MULTIPLE",
        )
        return f"0 frames, {res['mpi_thread_level']}"

    # 3. Single frame (zero-frame ranks handled cleanly)
    def test_single_frame() -> str:
        f = _make_sample_frames(1)
        f[0]["detections"] = [
            _make_person(10, 10, 50, 50),
            _make_person(60, 20, 100, 60),
            _make_person(200, 10, 240, 70),
            _make_person(20, 150, 60, 210),
        ]
        res = pipeline.run_hybrid_density(f, num_processes=4, omp_threads=2)
        assert res["world_size"] == 4
        assert [rs["frames_processed"] for rs in res["rank_stats"]] == [1, 0, 0, 0]
        assert res["frames"][0]["overall_density"] == 5.21
        assert res["frames"][0]["overall_level"] == "Medium"
        return "4P×2T on 1 frame -> [1,0,0,0], overall=5.21 Medium"

    # 4. 1P×1T execution
    def test_1x1() -> str:
        frames = _make_sample_frames(12)
        res = pipeline.run_hybrid_density(frames, num_processes=1, omp_threads=1)
        assert res["world_size"] == 1
        assert res["total_workers_actual"] == 1
        assert res["total_frames_processed"] == 12
        return "1P×1T verified (actual_workers=1)"

    # 5. Multiple MPI processes & OpenMP threads + order + no duplicates
    def test_multi_hybrid() -> str:
        frames = _make_sample_frames(53)
        res = pipeline.run_hybrid_density(frames, num_processes=2, omp_threads=4)
        assert res["world_size"] == 2
        assert res["total_frames_processed"] == 53
        assert [rs["frames_processed"] for rs in res["rank_stats"]] == [27, 26]
        for rs in res["rank_stats"]:
            assert rs["actual_omp_threads"] >= 1
        for i, out in enumerate(res["frames"]):
            assert out["frame_index"] == i
            assert out["filename"] == f"frame_{i + 1:06d}.jpg"
            assert out["total_people"] == (i % 5)
            assert out["owner_rank"] in (0, 1)
            assert 0 <= out["thread_id"] < 4
        return f"2P×4T on 53 frames -> [27, 26], actual_workers={res['total_workers_actual']}"

    # 6. Exact numerical match vs Stage 5 Python sequential DensityEstimator
    def test_matches_stage5() -> str:
        frames = _make_sample_frames(19)
        py_est = DensityEstimator(rows=2, columns=2)
        hyb = pipeline.run_hybrid_density(frames, num_processes=2, omp_threads=2)
        for inp, hf in zip(frames, hyb["frames"]):
            pf = py_est.estimate_density(
                inp["image_width"], inp["image_height"], inp["detections"]
            )
            assert hf["total_people"] == pf["total_people"]
            assert hf["overall_density"] == pf["overall_density"]
            assert hf["overall_level"] == pf["overall_level"]
            for rh, rp in zip(hf["regions"], pf["regions"]):
                assert rh["region_name"] == rp["region_name"]
                assert rh["people_count"] == rp["people_count"]
                assert rh["area_pixels"] == rp["area_pixels"]
                assert rh["normalized_density"] == rp["normalized_density"]
                assert rh["density_level"] == rp["density_level"]
        return "19 frames match Stage 5 Python exactly"

    # 7. Invalid bounding box handling
    def test_invalid_bbox() -> str:
        bad = [
            {
                "frame_index": 0,
                "filename": "bad.jpg",
                "image_width": 320,
                "image_height": 240,
                "detections": [_make_person(120, 10, 40, 60)],
            }
        ]
        try:
            pipeline.run_hybrid_density(bad, num_processes=2, omp_threads=2)
        except RuntimeError as exc:
            assert "Invalid bounding box" in str(exc)
            return "invalid bbox cleanly rejected across hybrid ranks"
        raise AssertionError("Expected RuntimeError for invalid bbox")

    # 8. Invalid config error handling
    def test_invalid_config() -> str:
        try:
            pipeline.run_hybrid_density([], num_processes=0, omp_threads=2)
        except ValueError:
            return "num_processes=0 rejected cleanly"
        raise AssertionError("Expected ValueError for num_processes=0")

    # 9. Benchmark speedup & hybrid efficiency formulas
    def test_formulas() -> str:
        assert HybridBenchmark.calculate_total_workers(2, 4) == 8
        assert HybridBenchmark.calculate_speedup(800.0, 400.0) == 2.0
        assert abs(HybridBenchmark.calculate_efficiency(2.0, 8) - 25.0) < 1e-9
        assert HybridBenchmark.calculate_efficiency(2.0, 0) == 0.0
        return "workers=P×T, speedup=Seq/Hyb, eff=S/W×100 verified"

    # 10. End-to-end HybridPipeline on synthetic_test.mp4
    def test_e2e_pipeline() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            summary = pipeline.run_pipeline(
                video_path="videos/synthetic_test.mp4",
                output_root=Path(tmp) / "hyb_out",
                num_processes=2,
                omp_threads=2,
                interval=15,
            )
            assert summary["processing_mode"] == "Hybrid MPI+OpenMP"
            assert summary["world_size"] == 2
            assert summary["total_frames_processed"] == 6
            assert len(summary["density_reports"]) == 6
            t = summary["timings_ms"]
            assert t["sum_of_stages"] <= t["full_pipeline_wall_clock"] + 1e-6
        return f"6 frames via 2P×2T (actual_workers={summary['total_workers_actual']})"

    # 11. Benchmark JSON & CSV outputs
    def test_benchmark_outputs() -> str:
        jpath = PROJECT_ROOT / "results" / "benchmarks" / "hybrid_benchmark.json"
        cpath = PROJECT_ROOT / "results" / "benchmarks" / "hybrid_benchmark.csv"
        if not jpath.exists() or not cpath.exists():
            raise AssertionError("hybrid_benchmark.json/csv missing — run hybrid_benchmark.py first")
        data = json.loads(jpath.read_text(encoding="utf-8"))
        assert data["processing_mode"] == "Hybrid MPI+OpenMP"
        assert len(data["end_to_end_hybrid_results"]) >= 8
        rows = list(csv.DictReader(cpath.open("r", encoding="utf-8")))
        assert len(rows) >= 19
        return f"JSON & CSV valid ({len(rows)} rows)"

    check("1. Hybrid binary initialization", test_init)
    check("2. Empty input & MPI_Init_thread level", test_empty)
    check("3. Single frame & zero-frame ranks", test_single_frame)
    check("4. 1P×1T hybrid execution", test_1x1)
    check("5. 2P×4T unequal frames, order & thread IDs", test_multi_hybrid)
    check("6. Exact match vs Stage 5 Python", test_matches_stage5)
    check("7. Invalid bbox rejected cleanly", test_invalid_bbox)
    check("8. Invalid process count rejected", test_invalid_config)
    check("9. Hybrid speedup & efficiency formulas", test_formulas)
    check("10. End-to-end HybridPipeline on synthetic_test.mp4", test_e2e_pipeline)
    check("11. Hybrid benchmark JSON & CSV validity", test_benchmark_outputs)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
