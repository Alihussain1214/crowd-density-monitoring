"""Stage 5 unit & integration test suite for python/processing/density_estimator.py.

Uses predictable synthetic detection dictionaries (no YOLO model download or
real-person video required). Tests all 12 required scenarios plus non-person
filtering and JSON round-trip validation.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.processing.density_estimator import DensityEstimator  # noqa: E402


def _make_person(x1: float, y1: float, x2: float, y2: float, conf: float = 0.85) -> dict:
    """Helper to construct a Stage 4-compatible person detection dict."""
    return {
        "class_id": 0,
        "class_name": "person",
        "confidence": conf,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _find_region(report: dict, name: str) -> dict:
    """Helper to look up a region entry by name."""
    for region in report["regions"]:
        if region["region_name"] == name:
            return region
    raise KeyError(f"Region '{name}' not found in report.")


def run_tests() -> int:
    print("=== Stage 5: DensityEstimator Verification ===")
    passed = 0
    failed = 0

    def check(test_name: str, fn) -> None:
        nonlocal passed, failed
        try:
            detail = fn()
            passed += 1
            suffix = f" ({detail})" if detail else ""
            print(f"  [PASS] {test_name}{suffix}")
        except Exception as exc:
            failed += 1
            print(f"  [FAIL] {test_name} -> {type(exc).__name__}: {exc}")

    # 1. Creating the DensityEstimator object
    def test_init() -> str:
        est = DensityEstimator(rows=2, columns=2)
        assert est.rows == 2 and est.columns == 2
        assert est.thresholds == {"medium_min": 5.0, "high_min": 15.0, "critical_min": 30.0}
        return "2x2 grid, default thresholds"

    # 2. Processing an image with zero detected people
    def test_zero_people() -> str:
        est = DensityEstimator()
        result = est.estimate_density(320, 240, [])
        assert result["total_people"] == 0
        assert result["overall_density"] == 0.0
        assert result["overall_level"] == "Low"
        assert len(result["regions"]) == 4
        for region in result["regions"]:
            assert region["people_count"] == 0
            assert region["normalized_density"] == 0.0
            assert region["density_level"] == "Low"
        return "0 people -> all 4 regions Low"

    # 3. Processing one detected person
    def test_one_person() -> str:
        est = DensityEstimator()
        det = [_make_person(20, 20, 60, 80)]  # center = (40, 50) -> Top Left
        result = est.estimate_density(320, 240, det)
        assert result["total_people"] == 1
        tl = _find_region(result, "Top Left")
        assert tl["people_count"] == 1
        assert _find_region(result, "Top Right")["people_count"] == 0
        assert _find_region(result, "Bottom Left")["people_count"] == 0
        assert _find_region(result, "Bottom Right")["people_count"] == 0
        return "center (40, 50) -> Top Left"

    # 4. Processing multiple people in different regions (+ ignores non-person)
    def test_multiple_people_and_filter() -> str:
        est = DensityEstimator()
        detections = [
            _make_person(10, 10, 50, 50),     # center (30, 30)   -> Top Left
            _make_person(60, 20, 100, 60),    # center (80, 40)   -> Top Left
            _make_person(200, 10, 240, 70),   # center (220, 40)  -> Top Right
            _make_person(20, 150, 60, 210),   # center (40, 180)  -> Bottom Left
            # Non-person object (car, class_id=2) must NOT be counted
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.91,
                "bbox": {"x1": 200, "y1": 150, "x2": 300, "y2": 220},
            },
        ]
        result = est.estimate_density(320, 240, detections)
        assert result["total_people"] == 4
        assert _find_region(result, "Top Left")["people_count"] == 2
        assert _find_region(result, "Top Right")["people_count"] == 1
        assert _find_region(result, "Bottom Left")["people_count"] == 1
        assert _find_region(result, "Bottom Right")["people_count"] == 0
        return "TL=2, TR=1, BL=1, BR=0 (car ignored)"

    # 5. Bounding-box center & region assignment
    def test_bbox_center_assignment() -> str:
        est = DensityEstimator()
        assert est.get_region_for_person({"x1": 0, "y1": 0, "x2": 100, "y2": 100}, 320, 240)[:3] == (0, 0, "Top Left")
        assert est.get_region_for_person({"x1": 180, "y1": 10, "x2": 260, "y2": 90}, 320, 240)[:3] == (0, 1, "Top Right")
        assert est.get_region_for_person({"x1": 20, "y1": 130, "x2": 80, "y2": 230}, 320, 240)[:3] == (1, 0, "Bottom Left")
        r, c, name, center = est.get_region_for_person({"x1": 200, "y1": 140, "x2": 300, "y2": 220}, 320, 240)
        assert (r, c, name) == (1, 1, "Bottom Right")
        assert center == (250.0, 180.0)
        return "all 4 quadrants verified"

    # 6. Correct region area calculation
    def test_region_area() -> str:
        est = DensityEstimator()
        result = est.estimate_density(320, 240, [])
        areas = [r["area_pixels"] for r in result["regions"]]
        assert areas == [19200, 19200, 19200, 19200]
        assert sum(areas) == 320 * 240
        return "160x120 = 19,200 px each (sum=76,800)"

    # 7. Correct normalized density calculation
    def test_normalized_density_math() -> str:
        est = DensityEstimator()
        # 4 people total: 2 in Top Left, 1 in Top Right, 1 in Bottom Left, 0 in Bottom Right
        detections = [
            _make_person(10, 10, 50, 50),
            _make_person(60, 20, 100, 60),
            _make_person(200, 10, 240, 70),
            _make_person(20, 150, 60, 210),
        ]
        result = est.estimate_density(320, 240, detections)
        # Overall: (4 / 76800) * 100000 = 5.20833... -> 5.21
        assert result["overall_density"] == 5.21
        assert result["overall_level"] == "Medium"
        # Top Left: (2 / 19200) * 100000 = 10.41666... -> 10.42
        tl = _find_region(result, "Top Left")
        assert tl["normalized_density"] == 10.42
        assert tl["density_level"] == "Medium"
        # Top Right: (1 / 19200) * 100000 = 5.20833... -> 5.21
        tr = _find_region(result, "Top Right")
        assert tr["normalized_density"] == 5.21
        assert tr["density_level"] == "Medium"
        return "overall=5.21, TL=10.42, TR=5.21"

    # 8. Classification thresholds: Low, Medium, High, Critical
    def test_classification() -> str:
        est = DensityEstimator()
        assert est.classify_density(0.0) == "Low"
        assert est.classify_density(4.99) == "Low"
        assert est.classify_density(5.0) == "Medium"
        assert est.classify_density(14.99) == "Medium"
        assert est.classify_density(15.0) == "High"
        assert est.classify_density(29.99) == "High"
        assert est.classify_density(30.0) == "Critical"
        assert est.classify_density(45.5) == "Critical"
        return "Low / Medium / High / Critical boundary checks"

    # 9. Invalid bounding box handling
    def test_invalid_bbox() -> str:
        est = DensityEstimator()
        invalid_boxes = [
            {"x1": 50, "y1": 20, "x2": 10, "y2": 80},   # x2 < x1
            {"x1": 10, "y1": 90, "x2": 50, "y2": 20},   # y2 < y1
            {"x1": -5, "y1": 10, "x2": 40, "y2": 60},   # negative coord
            {"x1": 10, "y1": 10, "x2": 50},             # missing y2
            "not-a-dict",
        ]
        for bad_box in invalid_boxes:
            try:
                est.get_region_for_person(bad_box, 320, 240)
            except ValueError:
                continue
            raise AssertionError(f"Expected ValueError for invalid bbox: {bad_box!r}")
        return "5 invalid bbox cases rejected"

    # 10. Invalid image dimension handling
    def test_invalid_dimensions() -> str:
        est = DensityEstimator()
        for w, h in [(0, 240), (320, 0), (-320, 240), (320, -10)]:
            try:
                est.estimate_density(w, h, [])
            except ValueError:
                continue
            raise AssertionError(f"Expected ValueError for dimensions ({w}, {h})")
        return "4 invalid dimension cases rejected"

    # 11. Saving a JSON report
    def test_save_json_report() -> str:
        est = DensityEstimator()
        stage4_sample = {
            "filename": "synthetic_frame.jpg",
            "person_count": 1,
            "detections": [_make_person(20, 20, 60, 80)],
            "inference_time_ms": 62.5,
            "device": "cpu",
        }
        report = est.process_detection_result(stage4_sample, image_width=320, image_height=240)
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "synthetic_frame_density.json"
            est.save_results(report, out_file)
            assert out_file.exists()
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            assert loaded["filename"] == "synthetic_frame.jpg"
            assert loaded["total_people"] == 1
            assert len(loaded["regions"]) == 4
            assert loaded["grid"] == {"rows": 2, "columns": 2}
        return "saved & reloaded JSON verified"

    # 12. Processing multiple Stage 4 detection results sequentially (cached JSON)
    def test_process_multiple_detection_files() -> str:
        est = DensityEstimator()
        with tempfile.TemporaryDirectory() as tmp:
            det_dir = Path(tmp) / "detections"
            out_dir = Path(tmp) / "density"
            det_dir.mkdir()

            samples = [
                {
                    "filename": "frame_000001.jpg",
                    "image_width": 320,
                    "image_height": 240,
                    "person_count": 0,
                    "detections": [],
                    "inference_time_ms": 61.0,
                    "device": "cpu",
                },
                {
                    "filename": "frame_000002.jpg",
                    "image_width": 320,
                    "image_height": 240,
                    "person_count": 4,
                    "detections": [
                        _make_person(10, 10, 50, 50),
                        _make_person(60, 20, 100, 60),
                        _make_person(200, 10, 240, 70),
                        _make_person(20, 150, 60, 210),
                    ],
                    "inference_time_ms": 63.2,
                    "device": "cpu",
                },
            ]
            for idx, sample in enumerate(samples, start=1):
                (det_dir / f"frame_{idx:06d}_detections.json").write_text(
                    json.dumps(sample, indent=2), encoding="utf-8"
                )

            summary = est.process_detection_directory(
                detection_dir=det_dir,
                output_dir=out_dir,
            )
            assert summary["source_mode"] == "cached-json"
            assert summary["images_processed"] == 2
            saved_files = sorted(out_dir.glob("*_density.json"))
            assert len(saved_files) == 2
            first = json.loads(saved_files[0].read_text(encoding="utf-8"))
            second = json.loads(saved_files[1].read_text(encoding="utf-8"))
            assert first["total_people"] == 0 and first["overall_level"] == "Low"
            assert second["total_people"] == 4 and second["overall_density"] == 5.21
        return "2 cached JSON files processed sequentially"

    check("1. Create DensityEstimator object", test_init)
    check("2. Zero detected people", test_zero_people)
    check("3. One detected person", test_one_person)
    check("4. Multiple people in regions & non-person filter", test_multiple_people_and_filter)
    check("5. Bounding-box center & region assignment", test_bbox_center_assignment)
    check("6. Region area calculation", test_region_area)
    check("7. Normalized density calculation", test_normalized_density_math)
    check("8. Classification (Low/Medium/High/Critical)", test_classification)
    check("9. Invalid bounding box handling", test_invalid_bbox)
    check("10. Invalid image dimension handling", test_invalid_dimensions)
    check("11. Save JSON report", test_save_json_report)
    check("12. Process multiple Stage 4 detection JSONs", test_process_multiple_detection_files)

    print(f"\n=== Test Summary: {passed} passed, {failed} failed (total {passed + failed}) ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_tests())
