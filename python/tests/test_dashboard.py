"""Verification tests for CROWDVISION tracking metrics, live analytics & reports."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.dashboard import data_loader, theme  # noqa: E402
from python.dashboard.tracking import compute_people_metrics  # noqa: E402


def run_tests() -> int:
    print("=== CROWDVISION People Counting & Live Results Verification ===")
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

    # 1. Repeated detections of the same tracked person do NOT inflate unique count
    def test_unique_tracking_no_inflation() -> str:
        # User's exact example: 5, 6, 5, 6 = 22 detections, only 6 unique tracked IDs!
        metrics = compute_people_metrics(
            frame_counts=[5, 6, 5, 6],
            frame_track_id_lists=[
                [1, 2, 3, 4, 5],
                [1, 2, 3, 4, 5, 6],
                [1, 2, 3, 4, 6],
                [1, 2, 3, 4, 5, 6],
            ],
            tracking_enabled=True,
        )
        assert metrics["unique_people_tracked"] == 6, f"Got {metrics['unique_people_tracked']}"
        assert metrics["total_person_detections"] == 22
        return "22 detections -> 6 unique tracked IDs"

    # 2. Total detections & unique people remain separate metrics
    def test_separate_metrics_without_tracking() -> str:
        metrics = compute_people_metrics(
            frame_counts=[5, 6, 5, 6],
            frame_track_id_lists=None,
            tracking_enabled=False,
        )
        assert metrics["total_person_detections"] == 22
        assert metrics["unique_people_tracked"] is None
        assert metrics["tracking_enabled"] is False
        return "tracking=False -> unique=None (N/A), total_detections=22"

    # 3. Average people per frame calculation
    def test_avg_people_per_frame() -> str:
        m = compute_people_metrics([5, 6, 5, 6], tracking_enabled=False)
        assert m["avg_people_per_frame"] == 5.5
        m_zero = compute_people_metrics([], tracking_enabled=False)
        assert m_zero["avg_people_per_frame"] == 0.0
        return "22 / 4 = 5.50; empty -> 0.0"

    # 4. Peak people per frame calculation
    def test_peak_people_per_frame() -> str:
        m = compute_people_metrics([2, 6, 4, 5], tracking_enabled=False)
        assert m["peak_crowd_count"] == 6
        return "max([2, 6, 4, 5]) = 6"

    # 5. Empty live comparison state string exists and no old benchmark auto-load
    def test_no_old_benchmarks_in_app() -> str:
        src = (PROJECT_ROOT / "python" / "dashboard" / "app.py").read_text(encoding="utf-8")
        assert "No live comparison available. Upload a video and run all four processing modes." in src
        assert "BENCHMARK_FILES" not in src
        assert "load_all_benchmarks" not in src
        assert "results/benchmarks" not in src
        assert "list_live_comparisons" not in src
        return "old benchmarks & auto-listed comparisons completely removed from app.py"

    # 6. Reports page uses only current run & has all 5 download buttons
    def test_reports_downloads_present() -> str:
        src = (PROJECT_ROOT / "python" / "dashboard" / "app.py").read_text(encoding="utf-8")
        for label in (
            "Current Processing Summary JSON",
            "Current Frame-Level Results CSV",
            "Current Density Report JSON",
            "Current Live Comparison JSON",
            "Current Live Comparison CSV",
        ):
            assert label in src, f"Missing download button: {label}"
        return "all 5 current-run download buttons verified"

    # 7. Theme helpers & syntax compilation
    def test_theme_and_syntax() -> str:
        bar = theme.render_top_bar(True, "IDLE // READY")
        assert "CROWDVISION" in bar
        app_path = PROJECT_ROOT / "python" / "dashboard" / "app.py"
        compile(app_path.read_text(encoding="utf-8"), str(app_path), "exec")
        return "theme & app.py compile cleanly"

    # 8. Live 4-mode comparison runner (isolated, cleaned up afterward)
    def test_live_comparison_runner() -> str:
        vid = PROJECT_ROOT / "videos" / "synthetic_test.mp4"
        cmp_dir, payload, err = data_loader.execute_all_modes_comparison(
            video_path=vid,
            interval=15,
            confidence_threshold=0.40,
            omp_threads=2,
            mpi_processes=2,
        )
        assert err == "" and cmp_dir is not None and payload is not None, f"Failed: {err}"
        assert len(payload["rows"]) == 4
        assert all("unique_people_tracked" in r for r in payload["rows"])
        assert all("avg_people_per_frame" in r for r in payload["rows"])
        assert all("peak_crowd_count" in r for r in payload["rows"])
        assert all("total_person_detections" in r for r in payload["rows"])

        # Clean up test artifacts
        primary = payload.get("primary_run_dir")
        if primary:
            bundle = data_loader.load_dashboard_run_bundle(Path(primary))
            assert bundle is not None
            csv_bytes = data_loader.build_frame_results_csv(bundle)
            assert b"frame_filename,people_in_frame" in csv_bytes
            den_json = data_loader.build_combined_density_json(bundle)
            assert '"avg_people_per_frame"' in den_json
            parent = Path(primary).parent
            prefix = cmp_dir.name[:13]
            for p in list(parent.iterdir()):
                if p.is_dir() and p.name.startswith(prefix):
                    shutil.rmtree(p, ignore_errors=True)
        shutil.rmtree(cmp_dir, ignore_errors=True)
        return "all 4 modes ran with ByteTrack + CSV/JSON exporters verified"

    check("1. Repeated track IDs do not inflate unique count", test_unique_tracking_no_inflation)
    check("2. Total detections vs unique people separate", test_separate_metrics_without_tracking)
    check("3. Average people per frame calculation", test_avg_people_per_frame)
    check("4. Peak people per frame calculation", test_peak_people_per_frame)
    check("5. No old benchmarks auto-loaded in analytics", test_no_old_benchmarks_in_app)
    check("6. Reports show current run & all 5 downloads", test_reports_downloads_present)
    check("7. Theme helpers & app.py compilation", test_theme_and_syntax)
    check("8. Live 4-mode comparison + ByteTrack + exports", test_live_comparison_runner)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
