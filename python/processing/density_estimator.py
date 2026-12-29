"""Grid-based crowd density estimation module (sequential processing).

This module provides a beginner-friendly ``DensityEstimator`` class that takes
Stage 4 person detections and:
1. Divides each image into a configurable grid (default: 2 rows x 2 columns:
   Top Left, Top Right, Bottom Left, Bottom Right).
2. Computes each detected person's bounding-box center point to assign them
   to a grid region.
3. Filters strictly to ``person`` detections (COCO class ID 0).
4. Calculates raw density (``people / area_pixels``) and normalized density
   (``(people / area_pixels) * 100000``) for each region and the full frame.
5. Classifies density into ``Low``, ``Medium``, ``High``, or ``Critical`` using
   configurable experimental thresholds.
6. Saves structured JSON reports in ``data/density_results/``.

NOTE: This is **Stage 5 (sequential only)**. No OpenMP, MPI, multiprocessing,
or multithreading is used here.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# COCO dataset class ID for "person".
PERSON_CLASS_ID = 0

# Default experimental thresholds based on normalized density
# (people per 100,000 pixels). Not official safety standards.
DEFAULT_THRESHOLDS = {
    "medium_min": 5.0,    # 5.0 to < 15.0  -> Medium
    "high_min": 15.0,     # 15.0 to < 30.0 -> High
    "critical_min": 30.0, # >= 30.0        -> Critical
}


class DensityEstimator:
    """Estimates grid-based crowd density from person detection results."""

    def __init__(
        self,
        rows: int = 2,
        columns: int = 2,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        """Configure grid dimensions and density classification thresholds.

        Args:
            rows: Number of grid rows (default: 2). Must be >= 1.
            columns: Number of grid columns (default: 2). Must be >= 1.
            thresholds: Optional dict with keys ``medium_min``, ``high_min``,
                and ``critical_min`` (normalized density per 100,000 pixels).
        """
        if not isinstance(rows, int) or rows < 1:
            raise ValueError(f"Grid rows must be an integer >= 1, got {rows!r}.")
        if not isinstance(columns, int) or columns < 1:
            raise ValueError(f"Grid columns must be an integer >= 1, got {columns!r}.")

        merged_thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds is not None:
            merged_thresholds.update(thresholds)

        self._validate_thresholds(merged_thresholds)

        self.rows = rows
        self.columns = columns
        self.thresholds = merged_thresholds

    @staticmethod
    def _validate_thresholds(thresholds: Dict[str, float]) -> None:
        """Validate that density thresholds are positive and strictly ordered."""
        required_keys = ("medium_min", "high_min", "critical_min")
        for key in required_keys:
            if key not in thresholds:
                raise ValueError(f"Missing required threshold key: '{key}'.")
            value = thresholds[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Threshold '{key}' must be a finite number, got {value!r}.")

        medium_min = float(thresholds["medium_min"])
        high_min = float(thresholds["high_min"])
        critical_min = float(thresholds["critical_min"])

        if not (0.0 < medium_min < high_min < critical_min):
            raise ValueError(
                "Thresholds must satisfy 0 < medium_min < high_min < critical_min; "
                f"got medium_min={medium_min}, high_min={high_min}, critical_min={critical_min}."
            )

    @staticmethod
    def _validate_dimensions(image_width: int, image_height: int) -> Tuple[int, int]:
        """Validate that image width and height are positive integers."""
        if (
            isinstance(image_width, bool)
            or not isinstance(image_width, int)
            or image_width <= 0
        ):
            raise ValueError(f"image_width must be a positive integer, got {image_width!r}.")
        if (
            isinstance(image_height, bool)
            or not isinstance(image_height, int)
            or image_height <= 0
        ):
            raise ValueError(f"image_height must be a positive integer, got {image_height!r}.")
        return image_width, image_height

    @staticmethod
    def _validate_bbox(bbox: object) -> Tuple[float, float, float, float]:
        """Validate a bounding-box dictionary and return ``(x1, y1, x2, y2)``."""
        if not isinstance(bbox, dict):
            raise ValueError(f"Bounding box must be a dict, got {type(bbox).__name__}.")

        coords = []
        for key in ("x1", "y1", "x2", "y2"):
            if key not in bbox:
                raise ValueError(f"Bounding box is missing coordinate '{key}'.")
            val = bbox[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(
                    f"Bounding box coordinate '{key}' must be a finite number, got {val!r}."
                )
            coords.append(float(val))

        x1, y1, x2, y2 = coords
        if x1 < 0 or y1 < 0:
            raise ValueError(f"Bounding box coordinates cannot be negative: {bbox}.")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Invalid bounding box bounds (require x2 > x1 and y2 > y1): {bbox}."
            )
        return x1, y1, x2, y2

    @staticmethod
    def _is_person_detection(detection: Dict[str, object]) -> bool:
        """Return True only if the detection represents a person (COCO class 0)."""
        class_id = detection.get("class_id", PERSON_CLASS_ID)
        class_name = detection.get("class_name", "person")
        if class_id != PERSON_CLASS_ID:
            return False
        if class_name is not None and str(class_name).strip().lower() != "person":
            return False
        return True

    def _region_name(self, row: int, col: int) -> str:
        """Return a human-readable name for a grid cell."""
        if self.rows == 2 and self.columns == 2:
            names = {
                (0, 0): "Top Left",
                (0, 1): "Top Right",
                (1, 0): "Bottom Left",
                (1, 1): "Bottom Right",
            }
            return names[(row, col)]
        return f"Row {row + 1}, Col {col + 1}"

    def _build_region_specs(self, image_width: int, image_height: int) -> List[Dict[str, object]]:
        """Compute pixel bounds and exact areas for every grid region.

        Uses integer division across row/column boundaries so that even for odd
        image dimensions, the regions tile the entire frame with no gaps or overlaps.
        """
        specs: List[Dict[str, object]] = []
        for r in range(self.rows):
            y_start = (r * image_height) // self.rows
            y_end = ((r + 1) * image_height) // self.rows
            region_height = y_end - y_start

            for c in range(self.columns):
                x_start = (c * image_width) // self.columns
                x_end = ((c + 1) * image_width) // self.columns
                region_width = x_end - x_start
                area_pixels = region_width * region_height

                specs.append(
                    {
                        "row": r,
                        "col": c,
                        "region_name": self._region_name(r, c),
                        "x_start": x_start,
                        "y_start": y_start,
                        "x_end": x_end,
                        "y_end": y_end,
                        "width": region_width,
                        "height": region_height,
                        "area_pixels": area_pixels,
                    }
                )
        return specs

    def classify_density(self, normalized_density: float) -> str:
        """Classify normalized density (people per 100,000 pixels).

        Default experimental thresholds:
            - ``0`` or ``< 5``   -> ``"Low"``
            - ``5`` to ``< 15``  -> ``"Medium"``
            - ``15`` to ``< 30`` -> ``"High"``
            - ``>= 30``          -> ``"Critical"``
        """
        if (
            isinstance(normalized_density, bool)
            or not isinstance(normalized_density, (int, float))
            or not math.isfinite(normalized_density)
            or normalized_density < 0
        ):
            raise ValueError(
                f"normalized_density must be a non-negative finite number, got {normalized_density!r}."
            )

        if normalized_density < self.thresholds["medium_min"]:
            return "Low"
        if normalized_density < self.thresholds["high_min"]:
            return "Medium"
        if normalized_density < self.thresholds["critical_min"]:
            return "High"
        return "Critical"

    def get_region_for_person(
        self,
        bbox: Dict[str, object],
        image_width: int,
        image_height: int,
    ) -> Tuple[int, int, str, Tuple[float, float]]:
        """Determine which grid region contains a person's bounding-box center.

        Args:
            bbox: Dictionary containing ``x1``, ``y1``, ``x2``, ``y2``.
            image_width: Width of the image in pixels (> 0).
            image_height: Height of the image in pixels (> 0).

        Returns:
            Tuple ``(row_index, col_index, region_name, (center_x, center_y))``.

        Raises:
            ValueError: If image dimensions or bounding-box coordinates are invalid.
        """
        width, height = self._validate_dimensions(image_width, image_height)
        x1, y1, x2, y2 = self._validate_bbox(bbox)

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0

        # Ensure center stays inside valid pixel bounds for edge detections.
        if center_x >= width:
            center_x_clamped = width - 1e-6
        else:
            center_x_clamped = center_x

        if center_y >= height:
            center_y_clamped = height - 1e-6
        else:
            center_y_clamped = center_y

        col_idx = min(self.columns - 1, int((center_x_clamped * self.columns) / width))
        row_idx = min(self.rows - 1, int((center_y_clamped * self.rows) / height))
        name = self._region_name(row_idx, col_idx)
        return row_idx, col_idx, name, (round(center_x, 2), round(center_y, 2))

    def estimate_density(
        self,
        image_width: int,
        image_height: int,
        detections: List[Dict[str, object]],
    ) -> Dict[str, object]:
        """Compute region-wise and overall crowd density from detections.

        Args:
            image_width: Image width in pixels.
            image_height: Image height in pixels.
            detections: List of Stage 4 detection dicts, each containing
                ``class_id``, ``class_name``, ``confidence``, and ``bbox``.

        Returns:
            Dictionary with total people, overall normalized density, overall
            classification, grid metadata, and per-region density metrics.
        """
        width, height = self._validate_dimensions(image_width, image_height)
        if not isinstance(detections, list):
            raise ValueError(f"detections must be a list, got {type(detections).__name__}.")

        region_specs = self._build_region_specs(width, height)
        counts = {(spec["row"], spec["col"]): 0 for spec in region_specs}
        total_people = 0

        for detection in detections:
            if not isinstance(detection, dict):
                raise ValueError(
                    f"Each detection entry must be a dict, got {type(detection).__name__}."
                )
            # Strictly ignore objects other than persons.
            if not self._is_person_detection(detection):
                continue

            bbox = detection.get("bbox")
            row_idx, col_idx, _, _ = self.get_region_for_person(bbox, width, height)
            counts[(row_idx, col_idx)] += 1
            total_people += 1

        regions_output: List[Dict[str, object]] = []
        for spec in region_specs:
            people_count = counts[(spec["row"], spec["col"])]
            area_pixels = int(spec["area_pixels"])
            raw_density = people_count / area_pixels if area_pixels > 0 else 0.0
            normalized_density = raw_density * 100000.0
            density_level = self.classify_density(normalized_density)

            regions_output.append(
                {
                    "region_name": spec["region_name"],
                    "people_count": people_count,
                    "area_pixels": area_pixels,
                    "raw_density": round(raw_density, 8),
                    "normalized_density": round(normalized_density, 2),
                    "density_level": density_level,
                }
            )

        total_area = width * height
        overall_raw_density = total_people / total_area if total_area > 0 else 0.0
        overall_normalized = overall_raw_density * 100000.0
        overall_level = self.classify_density(overall_normalized)

        return {
            "image_width": width,
            "image_height": height,
            "total_people": total_people,
            "overall_raw_density": round(overall_raw_density, 8),
            "overall_density": round(overall_normalized, 2),
            "overall_level": overall_level,
            "regions": regions_output,
            "grid": {
                "rows": self.rows,
                "columns": self.columns,
            },
            "thresholds": dict(self.thresholds),
        }

    def _resolve_image_dimensions(
        self,
        detection_result: Dict[str, object],
        frames_dir: Optional[str | Path] = None,
    ) -> Tuple[int, int]:
        """Read image dimensions from the detection dict or the source image file."""
        if "image_width" in detection_result and "image_height" in detection_result:
            return self._validate_dimensions(
                int(detection_result["image_width"]),
                int(detection_result["image_height"]),
            )

        candidate_paths: List[Path] = []
        if detection_result.get("image_path"):
            candidate_paths.append(Path(str(detection_result["image_path"])))
        if frames_dir is not None and detection_result.get("filename"):
            candidate_paths.append(Path(frames_dir) / str(detection_result["filename"]))

        for path in candidate_paths:
            if path.exists() and path.is_file():
                image = cv2.imread(str(path))
                if image is not None:
                    h, w = image.shape[:2]
                    return self._validate_dimensions(int(w), int(h))

        raise ValueError(
            "Could not determine image dimensions. Provide 'image_width' and "
            "'image_height' in detection_result or a valid image file path."
        )

    def process_detection_result(
        self,
        detection_result: Dict[str, object],
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        frames_dir: Optional[str | Path] = "data/extracted_frames",
    ) -> Dict[str, object]:
        """Process one Stage 4 detection result dictionary into a density report.

        Args:
            detection_result: Dictionary matching Stage 4 ``PersonDetector`` output.
            image_width: Optional explicit image width (auto-read if omitted).
            image_height: Optional explicit image height (auto-read if omitted).
            frames_dir: Fallback folder used to look up image dimensions by filename.

        Returns:
            Full density report dictionary ready to be saved as JSON.
        """
        if not isinstance(detection_result, dict):
            raise ValueError(
                f"detection_result must be a dict, got {type(detection_result).__name__}."
            )

        start_time = time.perf_counter()

        if image_width is not None and image_height is not None:
            width, height = self._validate_dimensions(image_width, image_height)
        else:
            width, height = self._resolve_image_dimensions(detection_result, frames_dir)

        detections = detection_result.get("detections", [])
        estimate = self.estimate_density(width, height, detections)

        processing_time_ms = (time.perf_counter() - start_time) * 1000.0
        filename = str(detection_result.get("filename", "unknown.jpg"))

        report: Dict[str, object] = {
            "filename": filename,
            "image_width": estimate["image_width"],
            "image_height": estimate["image_height"],
            "total_people": estimate["total_people"],
            "overall_raw_density": estimate["overall_raw_density"],
            "overall_density": estimate["overall_density"],
            "overall_level": estimate["overall_level"],
            "regions": estimate["regions"],
            "grid": estimate["grid"],
            "thresholds": estimate["thresholds"],
            "processing_time_ms": round(processing_time_ms, 3),
            "device": detection_result.get("device", "unknown"),
            "detection_inference_time_ms": detection_result.get("inference_time_ms"),
        }
        return report

    def save_results(
        self,
        results: Dict[str, object] | List[Dict[str, object]],
        output_path: str | Path,
    ) -> Path:
        """Save a density report (or batch summary) as a formatted JSON file."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        return destination

    def process_detection_directory(
        self,
        detection_dir: str | Path = "data/detection_results",
        output_dir: str | Path = "data/density_results",
        frames_dir: str | Path = "data/extracted_frames",
        model_path: str | Path = "models/yolov8n.pt",
        confidence_threshold: float = 0.40,
        save_detection_json: bool = True,
    ) -> Dict[str, object]:
        """Process Stage 4 detection results sequentially and save JSON reports.

        Smart integration with Stage 4 (without modifying ``person_detector.py``):
        1. If ``*.json`` detection files already exist in ``detection_dir``,
           loads them directly so YOLO does **not** run again.
        2. Otherwise, invokes Stage 4's ``PersonDetector`` on ``frames_dir``
           one frame at a time, optionally saves cached detection JSON files
           inside ``detection_dir``, and passes each result to
           ``process_detection_result()``.

        Returns:
            Summary dictionary with total frames processed and saved report paths.
        """
        det_dir = Path(detection_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        json_files = sorted(det_dir.glob("*.json")) if det_dir.exists() else []
        source_mode = "cached-json"
        reports: List[Dict[str, object]] = []
        saved_paths: List[str] = []

        batch_start = time.perf_counter()

        if json_files:
            # Reuse existing Stage 4 JSON detection files without running YOLO.
            for json_file in json_files:
                with json_file.open("r", encoding="utf-8") as handle:
                    detection_data = json.load(handle)

                # Skip any non-detection JSON summary file if present.
                if not isinstance(detection_data, dict) or "detections" not in detection_data:
                    continue

                report = self.process_detection_result(
                    detection_result=detection_data,
                    frames_dir=frames_dir,
                )
                stem = Path(str(report["filename"])).stem
                report_path = self.save_results(report, out_dir / f"{stem}_density.json")
                reports.append(report)
                saved_paths.append(str(report_path))
        else:
            # No JSON files cached yet: run Stage 4 PersonDetector sequentially.
            source_mode = "stage4-person-detector"
            src_frames_dir = Path(frames_dir)
            if not src_frames_dir.exists() or not src_frames_dir.is_dir():
                raise FileNotFoundError(
                    f"No detection JSON files in '{det_dir}' and frames directory "
                    f"'{src_frames_dir}' was not found."
                )

            frame_files = sorted(src_frames_dir.glob("*.jpg"))
            if not frame_files:
                return {
                    "source_mode": source_mode,
                    "images_processed": 0,
                    "output_dir": str(out_dir),
                    "total_processing_time_ms": 0.0,
                    "saved_reports": [],
                    "reports": [],
                }

            from python.detection.person_detector import PersonDetector

            detector = PersonDetector(
                model_path=model_path,
                confidence_threshold=confidence_threshold,
                device="cpu",
            )
            ok, msg = detector.load_model()
            if not ok:
                raise RuntimeError(msg)

            det_dir.mkdir(parents=True, exist_ok=True)
            for frame_path in frame_files:
                image = cv2.imread(str(frame_path))
                if image is None:
                    raise ValueError(f"OpenCV could not read image: {frame_path}")
                height, width = image.shape[:2]

                det_result = detector.detect_people(
                    image_path=frame_path,
                    output_dir=det_dir,
                    save_annotated=True,
                )
                # Cache Stage 4 detection JSON so future Stage 5 runs skip YOLO.
                if save_detection_json:
                    det_json_path = det_dir / f"{frame_path.stem}_detections.json"
                    self.save_results(det_result, det_json_path)

                report = self.process_detection_result(
                    detection_result=det_result,
                    image_width=int(width),
                    image_height=int(height),
                )
                report_path = self.save_results(
                    report, out_dir / f"{frame_path.stem}_density.json"
                )
                reports.append(report)
                saved_paths.append(str(report_path))

        total_time_ms = (time.perf_counter() - batch_start) * 1000.0
        summary = {
            "source_mode": source_mode,
            "images_processed": len(reports),
            "output_dir": str(out_dir),
            "total_processing_time_ms": round(total_time_ms, 3),
            "saved_reports": saved_paths,
            "reports": reports,
        }
        return summary


def main() -> int:
    """Command-line entry point for Stage 5 sequential crowd density estimation."""
    parser = argparse.ArgumentParser(
        description="Estimate grid-based crowd density from Stage 4 detection results."
    )
    parser.add_argument(
        "--detections-dir",
        default="data/detection_results",
        help="Folder containing cached detection JSON files (default: data/detection_results).",
    )
    parser.add_argument(
        "--frames-dir",
        default="data/extracted_frames",
        help="Folder containing extracted JPG frames if detection JSONs are not cached yet.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/density_results",
        help="Folder to save density JSON reports (default: data/density_results).",
    )
    parser.add_argument("--rows", type=int, default=2, help="Grid rows (default: 2).")
    parser.add_argument("--cols", type=int, default=2, help="Grid columns (default: 2).")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="YOLO confidence threshold used only if cached JSONs do not exist (default: 0.40).",
    )
    args = parser.parse_args()

    estimator = DensityEstimator(rows=args.rows, columns=args.cols)
    try:
        summary = estimator.process_detection_directory(
            detection_dir=args.detections_dir,
            output_dir=args.output_dir,
            frames_dir=args.frames_dir,
            confidence_threshold=args.conf,
        )
        print("=== Stage 5 Crowd Density Estimation Summary ===")
        print(f"Source mode          : {summary['source_mode']}")
        print(f"Images processed     : {summary['images_processed']}")
        print(f"Output directory     : {summary['output_dir']}")
        print(f"Total time (ms)      : {summary['total_processing_time_ms']}")
        print("\nPer-frame density summary:")
        for report in summary["reports"]:
            print(
                f"  {report['filename']} -> people={report['total_people']}, "
                f"overall_density={report['overall_density']}, "
                f"level={report['overall_level']}"
            )
        return 0
    except Exception as exc:
        print(f"Error during density estimation: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
