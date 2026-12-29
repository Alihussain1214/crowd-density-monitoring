"""Stage 4 test script for python/detection/person_detector.py.

Tests:
1. Pretrained YOLO nano model loading (explicitly on CPU).
2. Invalid image path handling.
3. Single-image reading & person detection execution.
4. Detection result dictionary structure.
5. Annotated image saving to data/detection_results/.
6. Processing all extracted JPG frames in data/extracted_frames/ sequentially.

NOTE: The Stage 3 synthetic video contains moving geometric shapes (circle and
rectangle), NOT real people. Zero detections on those frames is expected and
does NOT validate real-world person detection accuracy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from python.detection.person_detector import PersonDetector  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"
FRAMES_DIR = PROJECT_ROOT / "data" / "extracted_frames"
OUTPUT_DIR = PROJECT_ROOT / "data" / "detection_results"


def clean_previous_outputs(output_dir: Path) -> None:
    """Remove old test detection images before running a fresh batch."""
    if not output_dir.exists():
        return
    for jpg_file in output_dir.glob("*_detected.jpg"):
        jpg_file.unlink()


def run_tests() -> int:
    print("=== Stage 4: PersonDetector (YOLO CPU) Verification ===")
    failures = []

    detector = PersonDetector(
        model_path=MODEL_PATH,
        confidence_threshold=0.40,
        device="cpu",
    )

    # Test 1: Model loading on CPU
    print("\n[Test 1] YOLO nano model loading (CPU)")
    ok, msg = detector.load_model()
    if ok and detector.device == "cpu":
        print(f"  [PASS] {msg}")
        if MODEL_PATH.exists():
            size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
            print(f"    Model file size   : {size_mb:.2f} MB")
    else:
        print(f"  [FAIL] {msg}")
        return 1

    # Test 2: Invalid image handling
    print("\n[Test 2] Invalid image path handling")
    missing_image = FRAMES_DIR / "does_not_exist_image.jpg"
    try:
        detector.detect_people(missing_image, output_dir=OUTPUT_DIR)
        print("  [FAIL] Expected FileNotFoundError for missing image.")
        failures.append("Invalid image handling")
    except FileNotFoundError as exc:
        print(f"  [PASS] Raised clear error: {exc}")
    except Exception as exc:
        print(f"  [FAIL] Unexpected exception type: {type(exc).__name__}: {exc}")
        failures.append("Invalid image handling")

    # Verify extracted frames from Stage 3 exist
    frame_files = sorted(FRAMES_DIR.glob("*.jpg"))
    if not frame_files:
        print(
            f"\n[FAIL] No extracted frames found in {FRAMES_DIR}. "
            "Run Stage 3's test_video_processor.py first."
        )
        return 1

    clean_previous_outputs(OUTPUT_DIR)

    # Test 3, 4, 5: Single image reading, detection, structure, saving
    print("\n[Test 3] Single-image detection & result structure")
    sample_frame = frame_files[0]
    try:
        single_result = detector.detect_people(
            image_path=sample_frame,
            output_dir=OUTPUT_DIR,
            save_annotated=True,
        )
        required_keys = {
            "filename",
            "image_path",
            "person_count",
            "detections",
            "annotated_image_path",
            "inference_time_ms",
            "device",
            "confidence_threshold",
        }
        assert required_keys.issubset(single_result.keys()), "Missing result keys"
        assert single_result["device"] == "cpu", "Inference device is not CPU"
        assert isinstance(single_result["person_count"], int), "person_count not int"
        assert isinstance(single_result["detections"], list), "detections not list"
        annotated_path = Path(str(single_result["annotated_image_path"]))
        assert annotated_path.exists(), f"Annotated image missing: {annotated_path}"

        print("  [PASS] Detection executed and result structure validated.")
        print(f"    Saved annotated   : {annotated_path}")
        print(f"    Inference time    : {single_result['inference_time_ms']} ms")
        print(f"    Sample JSON output:\n{json.dumps(single_result, indent=4)}")
    except Exception as exc:
        print(f"  [FAIL] Single-image detection failed: {exc}")
        failures.append("Single-image detection")

    # Test 6: Process all extracted frames in data/extracted_frames/
    print("\n[Test 4] Processing all extracted frames sequentially")
    try:
        clean_previous_outputs(OUTPUT_DIR)
        summary = detector.process_directory(
            frames_dir=FRAMES_DIR,
            output_dir=OUTPUT_DIR,
        )
        saved_annotated = sorted(OUTPUT_DIR.glob("*_detected.jpg"))
        print(f"    Images processed  : {summary['images_processed']}")
        print(f"    Annotated saved   : {len(saved_annotated)}")
        print(f"    Total people      : {summary['total_people_detections']}")
        print(f"    Avg inference     : {summary['average_inference_time_ms']} ms/frame")
        print(f"    Total batch time  : {summary['total_processing_time_sec']} sec")
        for item in summary["results"]:
            print(
                f"      - {item['filename']}: people={item['person_count']}, "
                f"inference={item['inference_time_ms']} ms"
            )

        assert summary["images_processed"] == len(frame_files)
        assert len(saved_annotated) == len(frame_files)
        print("  [PASS] All extracted frames processed and annotated images saved.")
    except Exception as exc:
        print(f"  [FAIL] Batch frame processing failed: {exc}")
        failures.append("Batch frame processing")

    print("\n[NOTE] Stage 3 synthetic frames contain moving shapes, not real people.")
    print("       Zero detections is expected here; real-world accuracy requires")
    print("       testing with a real image/video containing people.")

    print("\n=== Test Summary ===")
    if failures:
        print(f"FAILED ({len(failures)}): {', '.join(failures)}")
        return 1
    print("ALL STAGE 4 TESTS PASSED SUCCESSFULLY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_tests())
