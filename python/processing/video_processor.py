"""Video input and frame extraction module using OpenCV.

This module provides a beginner-friendly ``VideoProcessor`` class for:
1. Loading a video file with OpenCV (``cv2.VideoCapture``).
2. Reading safe video metadata (resolution, FPS, frame count, duration).
3. Extracting frames at a configurable interval one frame at a time (low RAM).
4. Previewing a saved frame in a WSL-friendly way.
5. Releasing OpenCV resources properly.

Designed for Stage 3 of the Crowd Density Monitoring System project.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class VideoProcessor:
    """Handles loading a video, reading metadata, and extracting frames."""

    def __init__(self, video_path: Optional[str | Path] = None) -> None:
        """Initialize the processor.

        Args:
            video_path: Optional path to a video file. If provided, you can
                call ``load_video()`` or pass it directly to ``load_video(path)``.
        """
        self.video_path: Optional[Path] = Path(video_path) if video_path else None
        self.capture: Optional[cv2.VideoCapture] = None
        self.is_loaded: bool = False
        self.last_error: str = ""

    def __enter__(self) -> "VideoProcessor":
        """Support using ``with VideoProcessor() as processor:`` syntax."""
        if self.video_path is not None and not self.is_loaded:
            self.load_video(self.video_path)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Automatically release the video capture when leaving a ``with`` block."""
        self.release()

    def load_video(self, video_path: Optional[str | Path] = None) -> Tuple[bool, str]:
        """Open a video file using OpenCV's ``cv2.VideoCapture``.

        Args:
            video_path: Path to the video file. If omitted, uses the path given
                to ``__init__``.

        Returns:
            A tuple ``(success, message)`` describing whether the video opened.
        """
        # Release any previously opened video before opening a new one.
        self.release()

        if video_path is not None:
            self.video_path = Path(video_path)

        if self.video_path is None:
            self.last_error = "Error: No video path was provided."
            return False, self.last_error

        if not self.video_path.exists():
            self.last_error = f"Error: Video file not found: {self.video_path}"
            return False, self.last_error

        if not self.video_path.is_file():
            self.last_error = f"Error: Path is not a file: {self.video_path}"
            return False, self.last_error

        try:
            capture = cv2.VideoCapture(str(self.video_path))
        except Exception as exc:
            self.last_error = f"Error: OpenCV failed to open '{self.video_path}': {exc}"
            return False, self.last_error

        if not capture.isOpened():
            capture.release()
            self.last_error = (
                f"Error: Unable to open or decode video file: {self.video_path}. "
                "The file may be corrupted or use an unsupported format."
            )
            return False, self.last_error

        self.capture = capture
        self.is_loaded = True
        self.last_error = ""
        return True, f"Video loaded successfully: {self.video_path}"

    def get_metadata(self) -> Dict[str, object]:
        """Retrieve metadata properties from the currently loaded video.

        Safely handles invalid metadata such as zero, negative, or NaN FPS.

        Returns:
            A dictionary containing filename, filepath, width, height, fps,
            total_frames, and duration_seconds.

        Raises:
            RuntimeError: If called before a video is loaded.
        """
        if not self.is_loaded or self.capture is None or self.video_path is None:
            raise RuntimeError("No video is loaded. Call load_video() first.")

        raw_width = self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        raw_height = self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        raw_fps = self.capture.get(cv2.CAP_PROP_FPS)
        raw_frame_count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)

        width = max(0, int(raw_width)) if math.isfinite(raw_width) else 0
        height = max(0, int(raw_height)) if math.isfinite(raw_height) else 0
        fps = float(raw_fps) if math.isfinite(raw_fps) and raw_fps > 0 else 0.0
        total_frames = (
            max(0, int(round(raw_frame_count)))
            if math.isfinite(raw_frame_count)
            else 0
        )

        # Avoid division by zero when FPS metadata is missing or invalid.
        if fps > 0.0 and total_frames > 0:
            duration_seconds = round(total_frames / fps, 2)
        else:
            duration_seconds = 0.0

        return {
            "filename": self.video_path.name,
            "filepath": str(self.video_path),
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_seconds": duration_seconds,
        }

    def extract_frames(
        self,
        output_dir: str | Path = "data/extracted_frames",
        interval: int = 30,
        max_frames: Optional[int] = None,
        prefix: str = "frame",
        jpeg_quality: int = 90,
    ) -> int:
        """Read frames sequentially and save every ``interval``-th frame as JPG.

        Processes one frame at a time so the entire video is never loaded into RAM.

        Args:
            output_dir: Directory where JPG images will be saved.
            interval: Save 1 frame every ``interval`` frames (e.g. 30 saves
                frame index 0, 30, 60, ...). Must be >= 1.
            max_frames: Optional maximum number of frames to save.
            prefix: Filename prefix (default ``"frame"`` -> ``frame_000001.jpg``).
            jpeg_quality: JPG compression quality from 0 to 100.

        Returns:
            The number of frames successfully saved to disk.

        Raises:
            RuntimeError: If no video is currently loaded.
            ValueError: If ``interval`` is less than 1 or ``max_frames`` < 1.
        """
        if not self.is_loaded or self.capture is None:
            raise RuntimeError("No video is loaded. Call load_video() first.")
        if interval < 1:
            raise ValueError(f"Extraction interval must be >= 1, got {interval}.")
        if max_frames is not None and max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}.")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Reset to the first frame so repeated calls behave consistently.
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

        frame_index = 0
        saved_count = 0
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

        while True:
            ret, frame = self.capture.read()
            if not ret or frame is None:
                # End of video reached or frame could not be read.
                break

            if frame_index % interval == 0:
                saved_count += 1
                filename = f"{prefix}_{saved_count:06d}.jpg"
                destination = output_path / filename

                written = cv2.imwrite(str(destination), frame, encode_params)
                if not written:
                    saved_count -= 1
                    print(f"[WARN] Failed to save frame {frame_index} to {destination}")

                if max_frames is not None and saved_count >= max_frames:
                    break

            frame_index += 1

        return saved_count

    def preview_frame(
        self,
        frame_path: str | Path,
        save_preview_path: Optional[str | Path] = None,
    ) -> Dict[str, object]:
        """Load and preview a saved frame in a WSL-friendly way.

        In WSL (headless Linux), desktop GUI windows often cannot open.
        This method therefore:
        - Loads the frame with OpenCV.
        - Uses Matplotlib (non-GUI ``Agg`` backend) if installed to render a
          clean preview image with title and axes.
        - Otherwise falls back gracefully to OpenCV (no extra packages needed)
          and prints a clear summary of the frame properties.

        Args:
            frame_path: Path to a saved JPG/PNG frame image.
            save_preview_path: Optional output path to save a rendered preview.

        Returns:
            Dictionary summarizing preview details and backend used.
        """
        path = Path(frame_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Frame file not found: {path}")

        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"OpenCV could not read image file: {path}")

        height, width = image_bgr.shape[:2]
        channels = image_bgr.shape[2] if image_bgr.ndim == 3 else 1
        mean_brightness = float(np.mean(image_bgr))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        backend = "opencv-summary"
        rendered_to: Optional[str] = None

        # Prefer Matplotlib when available (keeps WSL headless-safe via 'Agg').
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            backend = "matplotlib"
            if save_preview_path is not None:
                preview_out = Path(save_preview_path)
                preview_out.parent.mkdir(parents=True, exist_ok=True)
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.imshow(image_rgb)
                ax.set_title(f"{path.name} ({width}x{height})")
                ax.axis("off")
                fig.tight_layout()
                fig.savefig(str(preview_out), dpi=100)
                plt.close(fig)
                rendered_to = str(preview_out)
        except ImportError:
            # Matplotlib is not installed yet; stay lightweight with OpenCV.
            if save_preview_path is not None:
                preview_out = Path(save_preview_path)
                preview_out.parent.mkdir(parents=True, exist_ok=True)
                annotated = image_bgr.copy()
                label = f"{path.name} | {width}x{height}"
                cv2.putText(
                    annotated,
                    label,
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imwrite(str(preview_out), annotated)
                rendered_to = str(preview_out)

        info: Dict[str, object] = {
            "frame_path": str(path),
            "width": width,
            "height": height,
            "channels": channels,
            "mean_brightness": round(mean_brightness, 2),
            "backend": backend,
            "preview_saved_to": rendered_to,
        }

        print("=== Frame Preview ===")
        print(f"File            : {info['frame_path']}")
        print(f"Resolution      : {info['width']}x{info['height']} ({channels} channels)")
        print(f"Mean brightness : {info['mean_brightness']}")
        print(f"Preview backend : {info['backend']}")
        if rendered_to:
            print(f"Preview image   : {rendered_to}")

        return info

    def release(self) -> None:
        """Release the underlying OpenCV VideoCapture resource safely."""
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass
        self.capture = None
        self.is_loaded = False


def _print_metadata(metadata: Dict[str, object]) -> None:
    """Pretty-print video metadata to the terminal."""
    print("=== Video Metadata ===")
    print(f"Filename         : {metadata['filename']}")
    print(f"Filepath         : {metadata['filepath']}")
    print(f"Resolution       : {metadata['width']} x {metadata['height']}")
    print(f"FPS              : {metadata['fps']}")
    print(f"Total frames     : {metadata['total_frames']}")
    print(f"Duration (sec)   : {metadata['duration_seconds']}")


def main() -> int:
    """Command-line entry point for inspecting a video and extracting frames."""
    parser = argparse.ArgumentParser(
        description="Inspect a video and extract frames at a configurable interval."
    )
    parser.add_argument("video_path", help="Path to the input video file.")
    parser.add_argument(
        "--output-dir",
        default="data/extracted_frames",
        help="Directory to save extracted JPG frames (default: data/extracted_frames).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Save every Nth frame (default: 30).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to save.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview the first extracted frame (WSL-safe).",
    )
    args = parser.parse_args()

    processor = VideoProcessor()
    try:
        success, message = processor.load_video(args.video_path)
        print(message)
        if not success:
            return 1

        metadata = processor.get_metadata()
        _print_metadata(metadata)
        print()

        saved_count = processor.extract_frames(
            output_dir=args.output_dir,
            interval=args.interval,
            max_frames=args.max_frames,
        )
        print(
            f"Extracted {saved_count} frame(s) into '{args.output_dir}' "
            f"(interval={args.interval})."
        )

        if args.preview and saved_count > 0:
            first_frame = Path(args.output_dir) / "frame_000001.jpg"
            if first_frame.exists():
                print()
                processor.preview_frame(first_frame)

        return 0
    except Exception as exc:
        print(f"Error while processing video: {exc}")
        return 1
    finally:
        processor.release()


if __name__ == "__main__":
    raise SystemExit(main())
