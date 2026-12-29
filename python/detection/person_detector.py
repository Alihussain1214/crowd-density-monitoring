"""Person detection module using a lightweight pretrained YOLO nano model.

This module provides a beginner-friendly ``PersonDetector`` class for:
1. Loading a pretrained COCO YOLO nano model (default: ``models/yolov8n.pt``)
   explicitly configured for **CPU inference** (no GPU required).
2. Reading an image one at a time using OpenCV.
3. Filtering YOLO detections strictly to COCO **class 0 (person)**.
4. Applying a configurable confidence threshold (default: ``0.40``).
5. Drawing bounding boxes and confidence labels onto the image.
6. Saving annotated images to ``data/detection_results/``.
7. Returning structured detection results including per-frame inference time.
8. Processing all JPG frames inside ``data/extracted_frames/`` sequentially
   (one image in RAM at a time).

Designed for Stage 4 of the Crowd Density Monitoring System project.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

# COCO dataset class ID for "person".
PERSON_CLASS_ID = 0


class PersonDetector:
    """Detects people in images/video frames using a pretrained YOLO nano model."""

    def __init__(
        self,
        model_path: str | Path = "models/yolov8n.pt",
        confidence_threshold: float = 0.40,
        device: str = "cpu",
    ) -> None:
        """Initialize detector settings.

        Args:
            model_path: Path where the pretrained YOLO weights file is stored
                (or will be downloaded to, e.g., ``models/yolov8n.pt``).
            confidence_threshold: Minimum confidence score (0.0 to 1.0) required
                to keep a person detection. Higher = fewer false alarms, lower =
                catches more uncertain detections.
            device: Inference device. Defaults to ``"cpu"`` so no GPU is needed.
        """
        if not (0.0 <= confidence_threshold <= 1.0):
            raise ValueError(
                f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold}."
            )

        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.device = device
        self.model = None
        self.is_loaded = False
        self.last_error = ""

    def load_model(self) -> Tuple[bool, str]:
        """Load the pretrained YOLO model and configure it for CPU inference.

        Returns:
            A tuple ``(success, message)`` describing the load result.
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            self.last_error = (
                f"Error: 'ultralytics' is not installed in the active environment: {exc}"
            )
            self.is_loaded = False
            return False, self.last_error

        try:
            # Ensure the models/ folder exists so downloaded weights stay organized.
            self.model_path.parent.mkdir(parents=True, exist_ok=True)

            # Load pretrained weights (downloads automatically if not present locally).
            model = YOLO(str(self.model_path))

            # Explicitly move model parameters to the target device (CPU by default).
            model.to(self.device)

            self.model = model
            self.is_loaded = True
            self.last_error = ""
            return (
                True,
                f"YOLO model loaded successfully: {self.model_path} (device={self.device})",
            )
        except Exception as exc:
            self.last_error = (
                f"Error: Failed to load YOLO model '{self.model_path}': {exc}"
            )
            self.model = None
            self.is_loaded = False
            return False, self.last_error

    def detect_people(
        self,
        image_path: str | Path,
        output_dir: Optional[str | Path] = "data/detection_results",
        save_annotated: bool = True,
    ) -> Dict[str, object]:
        """Detect people in a single image file.

        Reads the image, runs CPU YOLO inference filtered to COCO class 0
        (``person``), draws bounding boxes and confidence scores, saves the
        annotated image, and returns structured detection results.

        Args:
            image_path: Path to the input image/frame file.
            output_dir: Directory where the annotated image is saved.
            save_annotated: Whether to write the annotated image to disk.

        Returns:
            Dictionary containing:
                - ``filename``: Base image filename
                - ``image_path``: Input path string
                - ``person_count``: Number of detected people
                - ``detections``: List of dicts with ``bbox`` (x1, y1, x2, y2),
                  ``confidence``, ``class_id``, and ``class_name``
                - ``annotated_image_path``: Saved output path or ``None``
                - ``inference_time_ms``: Model inference time in milliseconds
                - ``device``: Inference device used (e.g., ``"cpu"``)
                - ``confidence_threshold``: Threshold applied

        Raises:
            RuntimeError: If called before ``load_model()``.
            FileNotFoundError: If ``image_path`` does not exist.
            ValueError: If OpenCV cannot decode ``image_path`` as an image.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("YOLO model is not loaded. Call load_model() first.")

        img_path = Path(image_path)
        if not img_path.exists() or not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"OpenCV could not read image file: {img_path}")

        # Run YOLO inference strictly on CPU and filter to class 0 ("person").
        start_time = time.perf_counter()
        results = self.model.predict(
            source=image,
            classes=[PERSON_CLASS_ID],
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )
        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        detections: List[Dict[str, object]] = []
        annotated = image.copy()

        # Ultralytics returns a list with one Result object per input image.
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                class_id = int(box.cls[0].item())
                if class_id != PERSON_CLASS_ID:
                    continue

                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": "person",
                        "confidence": round(confidence, 4),
                        "bbox": {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        },
                    }
                )

                # Draw green bounding box around detected person.
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)

                # Draw readable confidence label above the box.
                label = f"person {confidence:.2f}"
                label_y = max(20, y1 - 8)
                cv2.putText(
                    annotated,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )

        person_count = len(detections)

        # Overlay total count in the top-left corner for quick visual checking.
        summary_text = f"People: {person_count} | conf>={self.confidence_threshold:.2f}"
        cv2.putText(
            annotated,
            summary_text,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        annotated_path_str: Optional[str] = None
        if save_annotated and output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{img_path.stem}_detected.jpg"
            saved = cv2.imwrite(str(out_file), annotated)
            if not saved:
                raise RuntimeError(f"Failed to save annotated image to: {out_file}")
            annotated_path_str = str(out_file)

        return {
            "filename": img_path.name,
            "image_path": str(img_path),
            "person_count": person_count,
            "detections": detections,
            "annotated_image_path": annotated_path_str,
            "inference_time_ms": round(inference_time_ms, 2),
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
        }

    def process_directory(
        self,
        frames_dir: str | Path = "data/extracted_frames",
        output_dir: str | Path = "data/detection_results",
        pattern: str = "*.jpg",
    ) -> Dict[str, object]:
        """Process all matching image frames in a directory one at a time.

        Designed to work directly with the JPG frames generated by Stage 3's
        ``VideoProcessor`` without loading all images into RAM at once.

        Args:
            frames_dir: Folder containing extracted JPG frames.
            output_dir: Folder where annotated images will be saved.
            pattern: Glob pattern to match frame files (default: ``"*.jpg"``).

        Returns:
            Dictionary containing per-frame results and summary timing metrics.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("YOLO model is not loaded. Call load_model() first.")

        input_dir = Path(frames_dir)
        if not input_dir.exists() or not input_dir.is_dir():
            raise FileNotFoundError(f"Frames directory not found: {input_dir}")

        frame_files = sorted(input_dir.glob(pattern))
        if not frame_files:
            return {
                "frames_dir": str(input_dir),
                "output_dir": str(output_dir),
                "images_processed": 0,
                "total_people_detections": 0,
                "total_processing_time_sec": 0.0,
                "average_inference_time_ms": 0.0,
                "results": [],
            }

        results_list: List[Dict[str, object]] = []
        total_people = 0
        total_inference_ms = 0.0

        batch_start = time.perf_counter()
        for frame_path in frame_files:
            result = self.detect_people(
                image_path=frame_path,
                output_dir=output_dir,
                save_annotated=True,
            )
            results_list.append(result)
            total_people += int(result["person_count"])
            total_inference_ms += float(result["inference_time_ms"])

        total_time_sec = time.perf_counter() - batch_start
        avg_inference_ms = total_inference_ms / len(frame_files)

        return {
            "frames_dir": str(input_dir),
            "output_dir": str(output_dir),
            "images_processed": len(frame_files),
            "total_people_detections": total_people,
            "total_processing_time_sec": round(total_time_sec, 3),
            "average_inference_time_ms": round(avg_inference_ms, 2),
            "results": results_list,
        }


def main() -> int:
    """Command-line entry point for running person detection on frames or an image."""
    parser = argparse.ArgumentParser(
        description="Detect people in an image or folder of JPG frames using YOLO (CPU)."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="data/extracted_frames",
        help="Path to a single image or directory of JPG frames (default: data/extracted_frames).",
    )
    parser.add_argument(
        "--model",
        default="models/yolov8n.pt",
        help="Path to pretrained YOLO nano weights (default: models/yolov8n.pt).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/detection_results",
        help="Directory to save annotated images (default: data/detection_results).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Confidence threshold between 0.0 and 1.0 (default: 0.40).",
    )
    args = parser.parse_args()

    detector = PersonDetector(
        model_path=args.model,
        confidence_threshold=args.conf,
        device="cpu",
    )
    ok, msg = detector.load_model()
    print(msg)
    if not ok:
        return 1

    target = Path(args.input_path)
    try:
        if target.is_dir():
            summary = detector.process_directory(
                frames_dir=target,
                output_dir=args.output_dir,
            )
            print("\n=== Batch Detection Summary ===")
            print(f"Frames processed     : {summary['images_processed']}")
            print(f"Total people found   : {summary['total_people_detections']}")
            print(f"Avg inference (ms)   : {summary['average_inference_time_ms']}")
            print(f"Total time (sec)     : {summary['total_processing_time_sec']}")
            print("\nPer-frame results:")
            for item in summary["results"]:
                print(
                    f"  {item['filename']} -> people={item['person_count']}, "
                    f"inference={item['inference_time_ms']} ms"
                )
        else:
            result = detector.detect_people(
                image_path=target,
                output_dir=args.output_dir,
            )
            print("\n=== Detection Result ===")
            print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(f"Error during detection: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
