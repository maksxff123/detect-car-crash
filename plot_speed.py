import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt


SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from detect_car_dash.processing import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Track vehicles and plot their speed.")
    parser.add_argument("video", nargs="?", default="000002.mp4")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--csv", default="speeds.csv")
    parser.add_argument("--plot", default="speed_plot.png")
    parser.add_argument("--pixels-per-meter", type=float, default=None)
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    speeds = process_video(
        video=args.video,
        model_path=args.model,
        output_csv=args.csv,
        pixels_per_meter=args.pixels_per_meter,
        smooth_window=args.smooth_window,
        show=False,
    )

    calibrated = args.pixels_per_meter is not None
    longest = sorted(
        speeds, key=lambda track_id: len(speeds[track_id][0]), reverse=True
    )[:args.top]

    plt.figure(figsize=(12, 5))
    for track_id in longest:
        frames, px_speed, kmh_speed = speeds[track_id]
        values = kmh_speed if calibrated else px_speed
        plt.plot(frames, values, label=f"ID {track_id}")

    plt.xlabel("Frame")
    plt.ylabel("Speed (km/h)" if calibrated else "Speed (pixel/frame)")
    plt.title("Vehicle speed")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.plot, dpi=150)
    plt.show()

    print(f"Tracked vehicles: {len(speeds)}")
    print(f"Saved: {args.csv}, {args.plot}")


if __name__ == "__main__":
    main()