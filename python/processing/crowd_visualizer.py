"""Crowd density visualization and heatmap generation module (sequential CPU).

This module provides a beginner-friendly ``CrowdVisualizer`` class that consumes
the saved outputs from Stages 3, 4, and 5 without re-running YOLO or
recalculating density:
1. Original extracted frames from ``data/extracted_frames/`` (Stage 3).
2. Cached person detection JSON files from ``data/detection_results/`` (Stage 4/5).
3. Grid density JSON reports from ``data/density_results/`` (Stage 5).

Outputs:
- Density grid visualizations: ``data/visualization_results/<stem>_visualized.jpg``
- Crowd distribution heatmaps: ``data/heatmaps/<stem>_heatmap.jpg``
- Batch summary report: ``data/visualization_results/visualization_summary.json``

NOTE: This is **Stage 6 (sequential CPU only)**. No OpenMP, MPI,
multiprocessing, or multithreading is used here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure project root is importable when executed directly as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# COCO dataset class ID for "person".
PERSON_CLASS_ID = 0

# Default density level colors in OpenCV BGR format.
DEFAULT_LEVEL_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Low": (0, 200, 0),       # Green
    "Medium": (0, 230, 255),  # Yellow
    "High": (0, 140, 255),    # Orange
    "Critical": (0, 0, 255),  # Red
}


class CrowdVisualizer:
    """Draws crowd density grids and generates person-distribution heatmaps."""

    def __init__(
        self,
        level_colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
        grid_overlay_alpha: float = 0.14,
        heatmap_alpha: float = 0.45,
        blur_kernel_size: int = 51,
        colormap: int = cv2.COLORMAP_JET,
    ) -> None:
        """Configure colors and blending parameters for visualizations.

        Args:
            level_colors: Mapping of density level names to OpenCV BGR colors.
            grid_overlay_alpha: Transparency of the tinted cell fill (0.0–1.0).
            heatmap_alpha: Transparency of the heatmap overlay (0.0–1.0).
            blur_kernel_size: Gaussian blur kernel size for smoothing heatmaps.
                Converted to a positive odd integer if needed.
            colormap: OpenCV colormap constant (default: ``cv2.COLORMAP_JET``).
        """
        if not (0.0 <= grid_overlay_alpha <= 1.0):
            raise ValueError(
                f"grid_overlay_alpha must be between 0.0 and 1.0, got {grid_overlay_alpha}."
            )
        if not (0.0 <= heatmap_alpha <= 1.0):
            raise ValueError(
                f"heatmap_alpha must be between 0.0 and 1.0, got {heatmap_alpha}."
            )
        if not isinstance(blur_kernel_size, int) or blur_kernel_size < 1:
            raise ValueError(
                f"blur_kernel_size must be a positive integer, got {blur_kernel_size!r}."
            )

        colors = dict(DEFAULT_LEVEL_COLORS_BGR)
        if level_colors is not None:
            colors.update(level_colors)

        self.level_colors = colors
        self.grid_overlay_alpha = float(grid_overlay_alpha)
        self.heatmap_alpha = float(heatmap_alpha)
        # GaussianBlur requires an odd kernel size >= 3.
        kernel = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        self.blur_kernel_size = max(3, kernel)
        self.colormap = colormap

    def _get_level_color(self, level: str) -> Tuple[int, int, int]:
        """Return the BGR color for a density level name."""
        return self.level_colors.get(level, (200, 200, 200))

    @staticmethod
    def _is_person_detection(detection: Dict[str, object]) -> bool:
        """Return True only for COCO person detections (class ID 0)."""
        class_id = detection.get("class_id", PERSON_CLASS_ID)
        class_name = detection.get("class_name", "person")
        if class_id != PERSON_CLASS_ID:
            return False
        if class_name is not None and str(class_name).strip().lower() != "person":
            return False
        return True

    def load_image(self, image_path: str | Path) -> np.ndarray:
        """Load an original video frame using OpenCV.

        Raises:
            FileNotFoundError: If the image file does not exist.
            ValueError: If OpenCV fails to decode the image.
        """
        path = Path(image_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(
                f"Image file not found: {path}. "
                "Run Stage 3 (video_processor.py) to extract frames first."
            )

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"OpenCV could not read image file: {path}")
        return image

    def load_density_report(self, report_path: str | Path) -> Dict[str, object]:
        """Load a Stage 5 density JSON report.

        Raises:
            FileNotFoundError: If the report file is missing.
            ValueError: If the JSON is invalid or missing required keys.
        """
        path = Path(report_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(
                f"Density report not found: {path}. "
                "Run Stage 5 (python python/processing/density_estimator.py) first."
            )

        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in density report '{path}': {exc}") from exc

        required_keys = {"filename", "regions", "grid"}
        if not isinstance(data, dict) or not required_keys.issubset(data.keys()):
            raise ValueError(
                f"Density report '{path}' is missing required keys {sorted(required_keys)}."
            )
        return data

    def load_detection_result(self, detection_path: str | Path) -> Dict[str, object]:
        """Load a cached Stage 4 detection JSON result.

        Raises:
            FileNotFoundError: If the detection JSON file is missing.
            ValueError: If the JSON is invalid or missing ``detections``.
        """
        path = Path(detection_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(
                f"Detection JSON not found: {path}. "
                "Run Stage 5 (python python/processing/density_estimator.py) to cache "
                "Stage 4 detections first."
            )

        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in detection file '{path}': {exc}") from exc

        if not isinstance(data, dict) or "detections" not in data:
            raise ValueError(
                f"Detection JSON '{path}' must be an object containing 'detections'."
            )
        return data

    def draw_density_grid(
        self,
        image: np.ndarray,
        density_report: Dict[str, object],
    ) -> np.ndarray:
        """Draw the density grid, tinted regions, and labels onto a frame copy.

        Displays for each region:
        - Region name (e.g. Top Left)
        - People count
        - Density level (Low / Medium / High / Critical)
        - Normalized density (per 100,000 pixels)
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty NumPy array.")

        height, width = image.shape[:2]
        grid = density_report.get("grid", {})
        rows = int(grid.get("rows", 2))
        cols = int(grid.get("columns", 2))
        regions = density_report.get("regions", [])

        if rows < 1 or cols < 1:
            raise ValueError(f"Invalid grid dimensions in report: rows={rows}, cols={cols}.")
        if len(regions) != rows * cols:
            raise ValueError(
                f"Expected {rows * cols} regions for {rows}x{cols} grid, got {len(regions)}."
            )

        # Layer 1: translucent density tint inside each region.
        overlay = image.copy()
        region_bounds: List[Tuple[int, int, int, int, Dict[str, object]]] = []

        idx = 0
        for r in range(rows):
            y_start = (r * height) // rows
            y_end = ((r + 1) * height) // rows
            for c in range(cols):
                x_start = (c * width) // cols
                x_end = ((c + 1) * width) // cols
                region = regions[idx]
                idx += 1

                level = str(region.get("density_level", "Low"))
                color = self._get_level_color(level)
                cv2.rectangle(overlay, (x_start, y_start), (x_end - 1, y_end - 1), color, -1)
                region_bounds.append((x_start, y_start, x_end, y_end, region))

        output = cv2.addWeighted(
            overlay, self.grid_overlay_alpha, image, 1.0 - self.grid_overlay_alpha, 0
        )

        # Scale font size gently based on cell width so labels stay readable.
        cell_width = width / cols
        font_scale = max(0.34, min(0.65, cell_width / 420.0))
        thickness = 1 if font_scale < 0.5 else 2
        line_gap = int(round(font_scale * 34)) + 4
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Layer 2: crisp grid borders and readable text labels with dark backing.
        for x_start, y_start, x_end, y_end, region in region_bounds:
            level = str(region.get("density_level", "Low"))
            color = self._get_level_color(level)
            region_name = str(region.get("region_name", "Region"))
            people_count = int(region.get("people_count", 0))
            norm_density = float(region.get("normalized_density", 0.0))

            cv2.rectangle(output, (x_start, y_start), (x_end - 1, y_end - 1), color, 2)

            lines = [
                region_name,
                f"People: {people_count}",
                f"{level} ({norm_density:.2f})",
            ]

            pad_x = 6
            pad_y = 6
            text_x = x_start + pad_x
            text_y_start = y_start + pad_y

            # Measure compact backing rectangle so text stays readable on any background.
            max_w = 0
            for text in lines:
                (tw, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
                max_w = max(max_w, tw)

            box_w = min(x_end - x_start - 8, max_w + 8)
            box_h = min(y_end - y_start - 8, len(lines) * line_gap + 4)

            label_overlay = output.copy()
            cv2.rectangle(
                label_overlay,
                (text_x - 2, text_y_start - 2),
                (text_x - 2 + box_w, text_y_start - 2 + box_h),
                (15, 15, 15),
                -1,
            )
            output = cv2.addWeighted(label_overlay, 0.65, output, 0.35, 0)

            for i, text in enumerate(lines):
                y_pos = text_y_start + (i + 1) * line_gap - 5
                text_color = color if i == 2 else (255, 255, 255)
                cv2.putText(
                    output,
                    text,
                    (text_x + 2, y_pos),
                    font,
                    font_scale,
                    text_color,
                    thickness,
                    cv2.LINE_AA,
                )

        # Compact overall status bar in bottom-left corner of full frame.
        total_people = int(density_report.get("total_people", 0))
        overall_level = str(density_report.get("overall_level", "Low"))
        overall_density = float(density_report.get("overall_density", 0.0))
        overall_color = self._get_level_color(overall_level)
        footer = f"Total: {total_people} | Density: {overall_density:.2f} | {overall_level}"
        footer_scale = max(0.36, min(0.6, width / 900.0))
        (fw, fh), _ = cv2.getTextSize(footer, font, footer_scale, 1)
        cv2.rectangle(output, (4, height - fh - 12), (fw + 14, height - 4), (15, 15, 15), -1)
        cv2.putText(
            output,
            footer,
            (9, height - 9),
            font,
            footer_scale,
            overall_color,
            1,
            cv2.LINE_AA,
        )

        return output

    def generate_heatmap(
        self,
        image_height: int,
        image_width: int,
        detections: List[Dict[str, object]],
    ) -> np.ndarray:
        """Generate a color-mapped BGR heatmap from person center coordinates.

        If there are zero valid person detections, returns an all-zero (empty)
        BGR heatmap image so no misleading hotspots are drawn.
        """
        if image_width <= 0 or image_height <= 0:
            raise ValueError(
                f"Invalid image dimensions for heatmap: width={image_width}, height={image_height}."
            )

        accumulator = np.zeros((image_height, image_width), dtype=np.float32)
        point_radius = max(3, min(image_width, image_height) // 35)
        person_points = 0

        for detection in detections:
            if not isinstance(detection, dict) or not self._is_person_detection(detection):
                continue

            bbox = detection.get("bbox")
            if not isinstance(bbox, dict):
                continue

            try:
                x1 = float(bbox["x1"])
                y1 = float(bbox["y1"])
                x2 = float(bbox["x2"])
                y2 = float(bbox["y2"])
            except (KeyError, TypeError, ValueError):
                continue

            if x2 <= x1 or y2 <= y1:
                continue

            cx = int(round((x1 + x2) / 2.0))
            cy = int(round((y1 + y2) / 2.0))
            cx = max(0, min(image_width - 1, cx))
            cy = max(0, min(image_height - 1, cy))

            # Draw a small spot at the person's center; Gaussian blur spreads it smoothly.
            cv2.circle(accumulator, (cx, cy), point_radius, 1.0, -1)
            person_points += 1

        # Empty heatmap for zero-person frames: no fake hotspots or blue tint.
        if person_points == 0 or float(accumulator.max()) <= 0.0:
            return np.zeros((image_height, image_width, 3), dtype=np.uint8)

        # Ensure Gaussian kernel size stays odd and valid.
        ksize = self.blur_kernel_size
        blurred = cv2.GaussianBlur(accumulator, (ksize, ksize), 0)

        max_val = float(blurred.max())
        if max_val <= 0.0:
            return np.zeros((image_height, image_width, 3), dtype=np.uint8)

        normalized = np.clip((blurred / max_val) * 255.0, 0, 255).astype(np.uint8)
        colored_heatmap = cv2.applyColorMap(normalized, self.colormap)

        # Zero out background pixels that have essentially zero heat so they stay clean.
        colored_heatmap[normalized < 8] = 0
        return colored_heatmap

    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """Overlay a BGR heatmap onto the original image with transparency.

        If ``heatmap`` is completely empty (all zeros), returns an untouched
        copy of the original image so zero-person frames show no false color wash.
        """
        if image.shape[:2] != heatmap.shape[:2]:
            raise ValueError(
                f"Image shape {image.shape[:2]} does not match heatmap shape {heatmap.shape[:2]}."
            )

        blend_alpha = self.heatmap_alpha if alpha is None else float(alpha)
        if not (0.0 <= blend_alpha <= 1.0):
            raise ValueError(f"alpha must be between 0.0 and 1.0, got {blend_alpha}.")

        # For empty heatmaps, return a clean copy of the original frame.
        if not np.any(heatmap > 0):
            return image.copy()

        # Blend only where the heatmap has active intensity.
        mask = np.any(heatmap > 0, axis=2)
        blended = cv2.addWeighted(heatmap, blend_alpha, image, 1.0 - blend_alpha, 0)
        result = image.copy()
        result[mask] = blended[mask]
        return result

    def save_visualization(self, image: np.ndarray, output_path: str | Path) -> Path:
        """Save a density grid visualization image to disk."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dest), image):
            raise RuntimeError(f"Failed to save visualization image to: {dest}")
        return dest

    def save_heatmap(self, image: np.ndarray, output_path: str | Path) -> Path:
        """Save a heatmap image to disk."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dest), image):
            raise RuntimeError(f"Failed to save heatmap image to: {dest}")
        return dest

    def process_frame(
        self,
        image_path: str | Path,
        density_report_path: str | Path,
        detection_result_path: str | Path,
        visualization_dir: str | Path = "data/visualization_results",
        heatmap_dir: str | Path = "data/heatmaps",
    ) -> Dict[str, object]:
        """Load inputs and generate both visualization and heatmap for one frame."""
        frame_start = time.perf_counter()

        img_path = Path(image_path)
        image = self.load_image(img_path)
        density_report = self.load_density_report(density_report_path)
        detection_result = self.load_detection_result(detection_result_path)

        height, width = image.shape[:2]
        detections = detection_result.get("detections", [])

        # 1. Density grid visualization (kept separate from heatmap).
        visualized = self.draw_density_grid(image, density_report)
        vis_out = self.save_visualization(
            visualized, Path(visualization_dir) / f"{img_path.stem}_visualized.jpg"
        )

        # 2. Crowd heatmap generation & overlay.
        raw_heatmap = self.generate_heatmap(height, width, detections)
        heatmap_overlay = self.overlay_heatmap(image, raw_heatmap)
        heat_out = self.save_heatmap(
            heatmap_overlay, Path(heatmap_dir) / f"{img_path.stem}_heatmap.jpg"
        )

        total_people = int(density_report.get("total_people", 0))
        elapsed_ms = (time.perf_counter() - frame_start) * 1000.0

        return {
            "filename": img_path.name,
            "total_people": total_people,
            "overall_level": str(density_report.get("overall_level", "Low")),
            "visualization_path": str(vis_out),
            "heatmap_path": str(heat_out),
            "has_hotspots": bool(np.any(raw_heatmap > 0)),
            "processing_time_ms": round(elapsed_ms, 3),
        }

    def process_directory(
        self,
        frames_dir: str | Path = "data/extracted_frames",
        detections_dir: str | Path = "data/detection_results",
        density_dir: str | Path = "data/density_results",
        visualization_dir: str | Path = "data/visualization_results",
        heatmap_dir: str | Path = "data/heatmaps",
    ) -> Dict[str, object]:
        """Process all available extracted frames sequentially and save a summary JSON."""
        frames_path = Path(frames_dir)
        det_path = Path(detections_dir)
        den_path = Path(density_dir)
        vis_path = Path(visualization_dir)
        heat_path = Path(heatmap_dir)

        if not frames_path.exists() or not frames_path.is_dir():
            raise FileNotFoundError(
                f"Extracted frames directory not found: {frames_path}. "
                "Run Stage 3 (video_processor.py) first."
            )
        if not den_path.exists() or not den_path.is_dir():
            raise FileNotFoundError(
                f"Density reports directory not found: {den_path}. "
                "Run Stage 5 (density_estimator.py) first."
            )
        if not det_path.exists() or not det_path.is_dir():
            raise FileNotFoundError(
                f"Detections directory not found: {det_path}. "
                "Run Stage 4/5 to generate cached detection JSON files first."
            )

        frame_files = sorted(frames_path.glob("*.jpg"))
        if not frame_files:
            raise FileNotFoundError(
                f"No JPG frames found in '{frames_path}'. "
                "Run Stage 3 (video_processor.py) first."
            )

        vis_path.mkdir(parents=True, exist_ok=True)
        heat_path.mkdir(parents=True, exist_ok=True)

        batch_start = time.perf_counter()
        frame_summaries: List[Dict[str, object]] = []
        zero_people_count = 0
        with_people_count = 0

        for frame_file in frame_files:
            stem = frame_file.stem
            density_json = den_path / f"{stem}_density.json"
            detection_json = det_path / f"{stem}_detections.json"

            item = self.process_frame(
                image_path=frame_file,
                density_report_path=density_json,
                detection_result_path=detection_json,
                visualization_dir=vis_path,
                heatmap_dir=heat_path,
            )
            frame_summaries.append(item)

            if int(item["total_people"]) == 0:
                zero_people_count += 1
            else:
                with_people_count += 1

        total_time_ms = (time.perf_counter() - batch_start) * 1000.0
        summary: Dict[str, object] = {
            "total_frames_processed": len(frame_summaries),
            "total_visualizations_generated": len(frame_summaries),
            "total_heatmaps_generated": len(frame_summaries),
            "frames_with_zero_people": zero_people_count,
            "frames_with_people": with_people_count,
            "overall_processing_time_ms": round(total_time_ms, 3),
            "output_directories": {
                "visualizations": str(vis_path),
                "heatmaps": str(heat_path),
            },
            "frames": frame_summaries,
        }

        summary_file = vis_path / "visualization_summary.json"
        with summary_file.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        return summary


def main() -> int:
    """Command-line entry point for Stage 6 crowd visualization and heatmaps."""
    parser = argparse.ArgumentParser(
        description="Generate 2x2 density grid visualizations and heatmaps from Stages 3-5 outputs."
    )
    parser.add_argument("--frames-dir", default="data/extracted_frames")
    parser.add_argument("--detections-dir", default="data/detection_results")
    parser.add_argument("--density-dir", default="data/density_results")
    parser.add_argument("--vis-dir", default="data/visualization_results")
    parser.add_argument("--heatmap-dir", default="data/heatmaps")
    args = parser.parse_args()

    visualizer = CrowdVisualizer()
    try:
        summary = visualizer.process_directory(
            frames_dir=args.frames_dir,
            detections_dir=args.detections_dir,
            density_dir=args.density_dir,
            visualization_dir=args.vis_dir,
            heatmap_dir=args.heatmap_dir,
        )
        print("=== Stage 6 Crowd Visualization Summary ===")
        print(f"Frames processed          : {summary['total_frames_processed']}")
        print(f"Visualizations generated  : {summary['total_visualizations_generated']}")
        print(f"Heatmaps generated        : {summary['total_heatmaps_generated']}")
        print(f"Frames with zero people   : {summary['frames_with_zero_people']}")
        print(f"Frames with people        : {summary['frames_with_people']}")
        print(f"Overall processing (ms)   : {summary['overall_processing_time_ms']}")
        print(f"Visualizations dir        : {summary['output_directories']['visualizations']}")
        print(f"Heatmaps dir              : {summary['output_directories']['heatmaps']}")
        return 0
    except Exception as exc:
        print(f"Error during visualization: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
