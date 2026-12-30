from __future__ import annotations

import math
import mimetypes
import tempfile
from pathlib import Path
from typing import Dict, Union

import cv2
import numpy as np
from ultralytics import YOLO


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "yolo"
    / "ambulance"
    / "weights"
    / "best.pt"
)
AMBULANCE_CLASS_ID = 0
VIDEO_BATCH_SIZE = 16
MAX_VIDEO_DURATION_SECONDS = 120


class ModelNotTrainedError(FileNotFoundError):
    pass


def _decode_image(image: Union[bytes, bytearray, Path]) -> np.ndarray:
    if isinstance(image, Path):
        image = image.read_bytes()
    encoded = np.frombuffer(image, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Could not read the uploaded image")
    return decoded


def _ambulance_confidence(result) -> float:
    if result is None or result.boxes is None:
        return 0.0
    return max(
        (
            float(confidence)
            for confidence, class_id in zip(
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            )
            if int(class_id) == AMBULANCE_CLASS_ID
        ),
        default=0.0,
    )


def _video_suffix(content_type: str) -> str:
    media_type = content_type.split(";", 1)[0].strip().lower()
    return mimetypes.guess_extension(media_type) or ".mp4"


def _predict_video_file(video_path: Path, threshold: float, model_path: Path) -> Dict[str, object]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError("Could not read the uploaded video")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not determine the uploaded video's frame rate")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0 and frame_count / fps > MAX_VIDEO_DURATION_SECONDS:
            raise ValueError(
                f"Video must be {MAX_VIDEO_DURATION_SECONDS} seconds or shorter"
            )

        model = YOLO(str(model_path))
        frame_detections = []
        max_confidence = 0.0
        frames_processed = 0
        max_frames = math.ceil(fps * MAX_VIDEO_DURATION_SECONDS)
        end_of_video = False

        while True:
            frames = []
            for _ in range(VIDEO_BATCH_SIZE):
                ok, frame = capture.read()
                if not ok:
                    end_of_video = True
                    break
                if frames_processed + len(frames) >= max_frames:
                    raise ValueError(
                        f"Video must be {MAX_VIDEO_DURATION_SECONDS} seconds or shorter"
                    )
                frames.append(frame)

            if not frames:
                break

            results = model.predict(source=frames, conf=0.0, verbose=False)
            if len(results) != len(frames):
                raise ValueError("Could not analyze every frame in the uploaded video")

            for frame, result in enumerate(results):
                confidence = round(_ambulance_confidence(result), 4)
                frame_index = frames_processed + frame
                max_confidence = max(max_confidence, confidence)
                if confidence >= threshold:
                    frame_detections.append({
                        "frame": frame_index,
                        "timestamp_seconds": round(frame_index / fps, 2),
                        "confidence": confidence,
                    })
            frames_processed += len(frames)
            if end_of_video:
                break

        if frames_processed == 0:
            raise ValueError("Could not read frames from the uploaded video")
    finally:
        capture.release()

    return {
        "detected": max_confidence >= threshold,
        "confidence": max_confidence,
        "threshold": threshold,
        "duration_seconds": round(frames_processed / fps, 2),
        "frames_processed": frames_processed,
        "frame_detections": frame_detections,
    }


def predict_image(
    image: Union[bytes, bytearray, Path],
    threshold: float = 0.5,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, object]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")
    if not model_path.is_file():
        raise ModelNotTrainedError(
            "The YOLO ambulance model is not trained yet. Run "
            "python prepare_yolo_dataset.py and python train_yolo.py."
        )

    decoded = _decode_image(image)
    model = YOLO(str(model_path))
    results = model.predict(source=decoded, conf=0.0, verbose=False)
    confidence = _ambulance_confidence(results[0]) if results else 0.0
    confidence = round(confidence, 4)
    return {
        "detected": confidence >= threshold,
        "confidence": confidence,
        "threshold": threshold,
    }


def predict_video(
    video: Union[bytes, bytearray, Path],
    threshold: float = 0.5,
    model_path: Path = DEFAULT_MODEL_PATH,
    content_type: str = "video/mp4",
) -> Dict[str, object]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")
    if not model_path.is_file():
        raise ModelNotTrainedError(
            "The YOLO ambulance model is not trained yet. Run "
            "python prepare_yolo_dataset.py and python train_yolo.py."
        )

    if isinstance(video, Path):
        return _predict_video_file(video, threshold, model_path)
    if not video:
        raise ValueError("Video upload is empty")

    with tempfile.TemporaryDirectory() as temporary_directory:
        video_path = Path(temporary_directory) / f"upload{_video_suffix(content_type)}"
        video_path.write_bytes(video)
        return _predict_video_file(video_path, threshold, model_path)
