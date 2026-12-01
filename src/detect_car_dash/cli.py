import argparse

from .processing import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Track vehicles and estimate speed.")
    parser.add_argument("video", help="Path to the input video")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model path")
    parser.add_argument("--csv", default=None, help="Output CSV path")
    parser.add_argument("--output-video", default=None, help="Annotated output video")
    parser.add_argument(
        "--pixels-per-meter",
        type=float,
        default=None,
        help="Pixel-to-meter calibration value",
    )
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    speeds = process_video(
        video=args.video,
        model_path=args.model,
        output_csv=args.csv,
        output_video=args.output_video,
        pixels_per_meter=args.pixels_per_meter,
        smooth_window=args.smooth_window,
        show=not args.no_show,
    )
    print(f"Tracked vehicles: {len(speeds)}")
    if args.csv:
        print(f"Saved: {args.csv}")
    if args.output_video:
        print(f"Saved: {args.output_video}")


if __name__ == "__main__":
    main()
