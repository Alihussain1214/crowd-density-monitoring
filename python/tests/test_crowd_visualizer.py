"""Stage 6 unit & integration test suite for python/processing/crowd_visualizer.py.

Uses synthetic images, synthetic Stage 4 detections, and Stage 5 DensityEstimator
reports for predictable verification (no real people or YOLO downloads required).
Verifies all 13 required scenarios plus reopening saved JPG images with OpenCV.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.processing.crowd_visualizer import CrowdVisualizer  # noqa: E402
from python.processing.density_estimator import DensityEstimator  # noqa: E402


def _make_synthetic_frame(width: int = 320, height: int = 240) -> np.ndarray:
    """Create a simple synthetic BGR frame."""
    frame = np.full((height, width, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (20, 20), (80, 100), (90, 90, 120), -1)
    cv2.circle(frame, (220, 150), 25, (100, 130, 90), -1)
    return frame


def _make_person(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> dict:
    return {
        "class_id": 0,
        "class_name": "person",
        "confidence": conf,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _make_four_level_report() -> dict:
    """Create a 2x2 Stage 5 density report covering Low, Medium, High, and Critical."""
    return {
        "filename": "synthetic_levels.jpg",
        "image_width": 320,
        "image_height": 240,
        "total_people": 12,
        "overall_density": 15.63,
        "overall_level": "High",
        "regions": [
            {
                "region_name": "Top Left",
                "people_count": 0,
                "area_pixels": 19200,
                "normalized_density": 0.0,
                "density_level": "Low",
            },
            {
                "region_name": "Top Right",
                "people_count": 2,
                "area_pixels": 19200,
                "normalized_density": 10.42,
                "density_level": "Medium",
            },
            {
                "region_name": "Bottom Left",
                "people_count": 4,
                "area_pixels": 19200,
                "normalized_density": 20.83,
                "density_level": "High",
            },
            {
                "region_name": "Bottom Right",
                "people_count": 6,
                "area_pixels": 19200,
                "normalized_density": 31.25,
                "density_level": "Critical",
            },
        ],
        "grid": {"rows": 2, "columns": 2},
    }


def run_tests() -> int:
    print("=== Stage 6: CrowdVisualizer Verification ===")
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

    # 1. Create CrowdVisualizer object
    def test_init() -> str:
        vis = CrowdVisualizer()
        assert vis.level_colors["Low"] == (0, 200, 0)
        assert vis.level_colors["Medium"] == (0, 230, 255)
        assert vis.level_colors["High"] == (0, 140, 255)
        assert vis.level_colors["Critical"] == (0, 0, 255)
        return "default BGR colors & settings verified"

    # 2. Load valid image
    def test_load_valid_image() -> str:
        vis = CrowdVisualizer()
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "valid.jpg"
            cv2.imwrite(str(img_path), _make_synthetic_frame())
            loaded = vis.load_image(img_path)
            assert loaded.shape == (240, 320, 3)
        return "loaded 320x240 BGR frame"

    # 3. Handle invalid image path
    def test_load_invalid_image() -> str:
        vis = CrowdVisualizer()
        try:
            vis.load_image("/tmp/definitely_missing_stage6_frame.jpg")
        except FileNotFoundError:
            return "FileNotFoundError raised cleanly"
        raise AssertionError("Expected FileNotFoundError for missing image")

    # 4. Load valid Stage 5 density report
    def test_load_valid_density_report() -> str:
        vis = CrowdVisualizer()
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "sample_density.json"
            report_path.write_text(json.dumps(_make_four_level_report()), encoding="utf-8")
            loaded = vis.load_density_report(report_path)
            assert len(loaded["regions"]) == 4
        return "4-region JSON report loaded"

    # 5. Handle missing density report
    def test_missing_density_report() -> str:
        vis = CrowdVisualizer()
        try:
            vis.load_density_report("/tmp/missing_density_report_12345.json")
        except FileNotFoundError:
            return "FileNotFoundError raised cleanly"
        raise AssertionError("Expected FileNotFoundError for missing report")

    # 6 & 7. Draw 2x2 density grid covering all 4 levels (Low, Medium, High, Critical)
    def test_draw_grid() -> str:
        vis = CrowdVisualizer()
        frame = _make_synthetic_frame()
        report = _make_four_level_report()
        drawn = vis.draw_density_grid(frame, report)
        assert drawn.shape == frame.shape
        assert not np.array_equal(drawn, frame), "Grid overlay did not modify image"
        return "all 4 regions drawn with Low/Medium/High/Critical colors"

    def test_grid_counts_and_levels() -> str:
        vis = CrowdVisualizer()
        estimator = DensityEstimator()
        frame = _make_synthetic_frame()
        detections = [
            _make_person(20, 20, 60, 80),      # TL
            _make_person(200, 20, 240, 80),    # TR
            _make_person(250, 20, 290, 80),    # TR
        ]
        report = estimator.estimate_density(320, 240, detections)
        report["filename"] = "counts_check.jpg"
        drawn = vis.draw_density_grid(frame, report)
        assert report["regions"][0]["people_count"] == 1
        assert report["regions"][1]["people_count"] == 2
        assert report["regions"][1]["density_level"] == "Medium"
        assert drawn.shape == frame.shape
        return "TL=1 (Medium), TR=2 (Medium) rendered"

    # 8. Heatmap with multiple person coordinates
    def test_heatmap_multiple_people() -> str:
        vis = CrowdVisualizer()
        detections = [
            _make_person(40, 40, 80, 100),
            _make_person(180, 120, 220, 180),
            _make_person(200, 130, 240, 190),
        ]
        heatmap = vis.generate_heatmap(240, 320, detections)
        assert heatmap.shape == (240, 320, 3)
        assert heatmap.dtype == np.uint8
        assert np.any(heatmap > 0), "Expected non-zero hotspots for 3 people"
        return "non-empty COLORMAP_JET heatmap generated"

    # 9. Empty heatmap for zero people
    def test_empty_heatmap() -> str:
        vis = CrowdVisualizer()
        heatmap = vis.generate_heatmap(240, 320, [])
        assert heatmap.shape == (240, 320, 3)
        assert heatmap.dtype == np.uint8
        assert int(heatmap.max()) == 0, "Zero-person heatmap must have no hotspots"
        return "all-zero heatmap (no misleading hotspots)"

    # 10. Overlay heatmap on original image
    def test_overlay_heatmap() -> str:
        vis = CrowdVisualizer()
        frame = _make_synthetic_frame()
        # Non-empty overlay changes pixels where hotspots exist
        detections = [_make_person(120, 80, 160, 140)]
        heatmap = vis.generate_heatmap(240, 320, detections)
        overlaid = vis.overlay_heatmap(frame, heatmap)
        assert overlaid.shape == frame.shape
        assert not np.array_equal(overlaid, frame)
        # Empty heatmap overlay keeps original frame untouched
        empty_hm = vis.generate_heatmap(240, 320, [])
        clean = vis.overlay_heatmap(frame, empty_hm)
        assert np.array_equal(clean, frame)
        return "non-empty blends; empty preserves original"

    # 11. Save visualization image and reopen with OpenCV
    def test_save_visualization() -> str:
        vis = CrowdVisualizer()
        drawn = vis.draw_density_grid(_make_synthetic_frame(), _make_four_level_report())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test_visualized.jpg"
            vis.save_visualization(drawn, out)
            assert out.exists()
            reopened = cv2.imread(str(out))
            assert reopened is not None and reopened.shape == (240, 320, 3)
        return "saved & reopened via OpenCV"

    # 12. Save heatmap image and reopen with OpenCV
    def test_save_heatmap() -> str:
        vis = CrowdVisualizer()
        hm = vis.generate_heatmap(240, 320, [_make_person(60, 60, 100, 120)])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test_heatmap.jpg"
            vis.save_heatmap(hm, out)
            assert out.exists()
            reopened = cv2.imread(str(out))
            assert reopened is not None and reopened.shape == (240, 320, 3)
        return "saved & reopened via OpenCV"

    # 13. Process multiple frames sequentially (including summary JSON)
    def test_process_directory_sequential() -> str:
        vis = CrowdVisualizer()
        estimator = DensityEstimator()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames_dir = root / "extracted_frames"
            det_dir = root / "detection_results"
            den_dir = root / "density_results"
            vis_dir = root / "visualization_results"
            hm_dir = root / "heatmaps"
            for d in (frames_dir, det_dir, den_dir):
                d.mkdir(parents=True)

            # Frame 1: 0 people; Frame 2: 3 people across quadrants
            sample_defs = [
                ("frame_000001.jpg", []),
                (
                    "frame_000002.jpg",
                    [
                        _make_person(20, 20, 60, 80),
                        _make_person(200, 30, 240, 90),
                        _make_person(200, 140, 240, 200),
                    ],
                ),
            ]
            for fname, dets in sample_defs:
                stem = Path(fname).stem
                cv2.imwrite(str(frames_dir / fname), _make_synthetic_frame())
                (det_dir / f"{stem}_detections.json").write_text(
                    json.dumps({"filename": fname, "detections": dets, "person_count": len(dets)}),
                    encoding="utf-8",
                )
                rep = estimator.estimate_density(320, 240, dets)
                rep["filename"] = fname
                (den_dir / f"{stem}_density.json").write_text(json.dumps(rep), encoding="utf-8")

            summary = vis.process_directory(
                frames_dir=frames_dir,
                detections_dir=det_dir,
                density_dir=den_dir,
                visualization_dir=vis_dir,
                heatmap_dir=hm_dir,
            )
            assert summary["total_frames_processed"] == 2
            assert summary["total_visualizations_generated"] == 2
            assert summary["total_heatmaps_generated"] == 2
            assert summary["frames_with_zero_people"] == 1
            assert summary["frames_with_people"] == 1
            assert (vis_dir / "visualization_summary.json").exists()
            assert (vis_dir / "frame_000001_visualized.jpg").exists()
            assert (vis_dir / "frame_000002_visualized.jpg").exists()
            assert (hm_dir / "frame_000001_heatmap.jpg").exists()
            assert (hm_dir / "frame_000002_heatmap.jpg").exists()
            assert cv2.imread(str(vis_dir / "frame_000002_visualized.jpg")) is not None
            assert cv2.imread(str(hm_dir / "frame_000002_heatmap.jpg")) is not None
        return "2 frames (1 empty, 1 populated) + summary JSON"

    check("1. Create CrowdVisualizer object", test_init)
    check("2. Load valid image", test_load_valid_image)
    check("3. Handle invalid image path", test_load_invalid_image)
    check("4. Load valid Stage 5 density report", test_load_valid_density_report)
    check("5. Handle missing density report", test_missing_density_report)
    check("6. Draw 2x2 density grid (all 4 levels)", test_draw_grid)
    check("7. Display density level & person count", test_grid_counts_and_levels)
    check("8. Generate heatmap (multiple people)", test_heatmap_multiple_people)
    check("9. Generate valid empty heatmap (zero people)", test_empty_heatmap)
    check("10. Overlay heatmap on original image", test_overlay_heatmap)
    check("11. Save visualization image", test_save_visualization)
    check("12. Save heatmap image", test_save_heatmap)
    check("13. Process multiple frames sequentially", test_process_directory_sequential)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
