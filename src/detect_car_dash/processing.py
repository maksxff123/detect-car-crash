import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck


def median_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Smooth a signal with a centered moving median."""
    if len(values) == 0:
        return values
    if window < 3:
        return values.copy()

    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.array(
        [np.median(padded[index:index + window]) for index in range(len(values))]
    )


def calculate_speeds(
    tracks: dict[int, list[tuple[int, float, float]]],
    fps: float,
    pixels_per_meter: float | None,
    smooth_window: int = 5,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Calculate frame-based and, when calibrated, real-world vehicle speeds."""
    speeds: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for track_id, points in tracks.items():
        if len(points) < 2:
            continue

        points = sorted(points)
        frames = np.array([point[0] for point in points], dtype=np.int32)
        x = np.array([point[1] for point in points], dtype=np.float64)
        y = np.array([point[2] for point in points], dtype=np.float64)

        distances = np.hypot(np.diff(x), np.diff(y))
        frame_steps = np.maximum(np.diff(frames), 1)
        seconds = frame_steps / max(fps, 1.0)
        speed_px_per_second = median_smooth(distances / seconds, smooth_window)

        speed_px_per_frame = median_smooth(distances / frame_steps, smooth_window)
        speed_kmh = np.full(len(speed_px_per_second), np.nan, dtype=np.float64)
        if pixels_per_meter and pixels_per_meter > 0:
            speed_kmh = speed_px_per_second / pixels_per_meter * 3.6

        speeds[track_id] = (frames[1:], speed_px_per_frame, speed_kmh)

    return speeds


def write_speeds_csv(
    path: str | Path,
    speeds: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Write all track speeds to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["track_id", "frame", "speed_px_per_frame", "speed_kmh"]
        )
        for track_id, (frames, speed_px, speed_kmh) in speeds.items():
            for frame, px_speed, kmh_speed in zip(frames, speed_px, speed_kmh):
                kmh = "" if np.isnan(kmh_speed) else round(float(kmh_speed), 3)
                writer.writerow(
                    [track_id, int(frame), round(float(px_speed), 3), kmh]
                )


def process_video(
    video: str | Path,
    model_path: str | Path = "yolo11n.pt",
    output_csv: str | Path | None = None,
    output_video: str | Path | None = None,
    pixels_per_meter: float | None = None,
    smooth_window: int = 5,
    show: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Track vehicles and calculate their motion speed."""
    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()

    model = YOLO(str(model_path))
    tracks: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    results = model.track(
        source=str(video_path),
        tracker="bytetrack.yaml",
        classes=VEHICLE_CLASSES,
        stream=True,
        persist=True,
        verbose=False,
    )

    writer = None
    if output_video:
        output_path = Path(output_video)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_path), fourcc, fps or 30.0, (frame_width, frame_height)
        )

    for frame_index, result in enumerate(results):
        if result.boxes.id is not None:
            track_ids = result.boxes.id.int().cpu().tolist()
            centers = result.boxes.xywh[:, :2].cpu().tolist()
            for track_id, (x, y) in zip(track_ids, centers):
                tracks[track_id].append((frame_index, float(x), float(y)))

        frame = result.plot()
        if show:
            cv2.imshow("Vehicle tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if writer:
            writer.write(frame)

    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    speeds = calculate_speeds(
        tracks,
        fps=fps,
        pixels_per_meter=pixels_per_meter,
        smooth_window=smooth_window,
    )
    if output_csv:
        write_speeds_csv(output_csv, speeds)

    return speeds
