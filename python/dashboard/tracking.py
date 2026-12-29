"""Genuine ByteTrack person tracking helper & accurate crowd counting metrics.

Wraps the existing Stage 4 ``PersonDetector``'s loaded YOLOv8n CPU model using
Ultralytics' built-in ByteTrack tracker (``bytetrack.yaml``) WITHOUT modifying
``python/detection/person_detector.py`` or installing extra packages.

Metric definitions (strictly separated to avoid double-counting people):
- ``total_person_detections`` : Sum of all person detections across all frames.
- ``avg_people_per_frame``    : ``total_person_detections / num_frames``.
- ``peak_crowd_count``        : Maximum people detected in any single frame.
- ``unique_people_tracked``   : Count of distinct ByteTrack ``track_id`` values
                                across the video (``None`` if tracking was not
                                available/executed for that run).
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

import cv2

PERSON_CLASS_ID = 0


def _ensure_builtin_linear_assignment() -> bool:
    """Use Ultralytics' built-in pure-NumPy linear assignment when ``lap`` is absent.

    Avoids unexpected runtime ``pip install lap`` attempts while keeping genuine
    ByteTrack association active.
    """
    if importlib.util.find_spec("lap") is not None:
        return True
    try:
        from ultralytics.trackers.utils import matching

        if not getattr(matching, "_cv_patched_no_lap", False):
            orig_fn = matching.linear_assignment

            def _linear_assignment_no_lap(cost_matrix, thresh, use_lap=True):
                return orig_fn(cost_matrix, thresh, use_lap=False)

            matching.linear_assignment = _linear_assignment_no_lap
            matching._cv_patched_no_lap = True
        return True
    except Exception:
        return False


def track_people_in_frame(
    detector,
    image_path: str | Path,
    output_dir: Optional[str | Path] = None,
    save_annotated: bool = True,
) -> Dict[str, object]:
    """Run YOLOv8n + ByteTrack on one frame using the existing ``PersonDetector``.

    Falls back honestly (setting ``tracking_enabled=False`` and
    ``track_id=None``) if ByteTrack cannot execute safely.
    """
    img_path = Path(image_path)
    if not img_path.exists() or not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")

    image = cv2.imread(str(img_path))
    if image is None:
        raise ValueError(f"OpenCV could not read image file: {img_path}")

    tracking_ok = _ensure_builtin_linear_assignment()
    tracking_method = "ByteTrack (Ultralytics)"
    tracking_error = ""

    start_time = time.perf_counter()
    try:
        if tracking_ok and detector.model is not None:
            results = detector.model.track(
                source=image,
                classes=[PERSON_CLASS_ID],
                conf=detector.confidence_threshold,
                device=detector.device,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )
        else:
            raise RuntimeError("ByteTrack matcher unavailable.")
    except Exception as exc:
        # Honest fallback to plain detection — never pretend detections are tracked!
        tracking_ok = False
        tracking_method = "Unavailable (detection only)"
        tracking_error = f"{type(exc).__name__}: {exc}"
        results = detector.model.predict(
            source=image,
            classes=[PERSON_CLASS_ID],
            conf=detector.confidence_threshold,
            device=detector.device,
            verbose=False,
        )
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    detections: List[Dict[str, object]] = []
    frame_track_ids: List[int] = []
    annotated = image.copy()

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        ids_tensor = getattr(boxes, "id", None)
        for idx, box in enumerate(boxes):
            class_id = int(box.cls[0].item())
            if class_id != PERSON_CLASS_ID:
                continue

            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            track_id: Optional[int] = None
            if tracking_ok and ids_tensor is not None and idx < len(ids_tensor):
                track_id = int(ids_tensor[idx].item())
                frame_track_ids.append(track_id)

            det_entry: Dict[str, object] = {
                "class_id": class_id,
                "class_name": "person",
                "confidence": round(confidence, 4),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
            if track_id is not None:
                det_entry["track_id"] = track_id
            detections.append(det_entry)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = (
                f"ID {track_id} | {confidence:.2f}"
                if track_id is not None
                else f"person {confidence:.2f}"
            )
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )

    person_count = len(detections)
    cv2.putText(
        annotated,
        f"In Frame: {person_count} | conf>={detector.confidence_threshold:.2f}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    annotated_path_str: Optional[str] = None
    if save_annotated and output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{img_path.stem}_detected.jpg"
        if cv2.imwrite(str(out_file), annotated):
            annotated_path_str = str(out_file)

    return {
        "filename": img_path.name,
        "image_path": str(img_path),
        "person_count": person_count,
        "detections": detections,
        "track_ids": frame_track_ids,
        "tracking_enabled": tracking_ok,
        "tracking_method": tracking_method,
        "tracking_error": tracking_error,
        "annotated_image_path": annotated_path_str,
        "inference_time_ms": round(inference_time_ms, 2),
        "device": detector.device,
        "confidence_threshold": detector.confidence_threshold,
    }


def compute_people_metrics(
    frame_counts: Iterable[int],
    frame_track_id_lists: Optional[Iterable[Optional[Iterable[int]]]] = None,
    tracking_enabled: bool = False,
) -> Dict[str, object]:
    """Compute strictly separated people-counting metrics across analyzed frames.

    Example:
        Frame 1: counts=5, track_ids=[1,2,3,4,5]
        Frame 2: counts=6, track_ids=[1,2,3,4,5,6]
        Frame 3: counts=5, track_ids=[1,2,3,4,6]
        Frame 4: counts=6, track_ids=[1,2,3,4,5,6]
        -> total_person_detections = 22
        -> avg_people_per_frame    = 5.5
        -> peak_crowd_count        = 6
        -> unique_people_tracked   = 6   (NOT 22!)
    """
    counts = [max(0, int(c)) for c in frame_counts]
    num_frames = len(counts)
    total_detections = sum(counts)
    avg_per_frame = (total_detections / num_frames) if num_frames > 0 else 0.0
    peak_count = max(counts) if num_frames > 0 else 0

    unique_ids: Set[int] = set()
    has_valid_tracking = bool(tracking_enabled) and frame_track_id_lists is not None

    if has_valid_tracking:
        for tid_list in frame_track_id_lists:
            if tid_list is None:
                continue
            for tid in tid_list:
                unique_ids.add(int(tid))

    unique_people: Optional[int] = len(unique_ids) if has_valid_tracking else None

    return {
        "num_frames": num_frames,
        "total_person_detections": total_detections,
        "avg_people_per_frame": round(avg_per_frame, 2),
        "peak_crowd_count": peak_count,
        "unique_people_tracked": unique_people,
        "tracking_enabled": has_valid_tracking,
    }
