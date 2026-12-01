# Detect Car Dash

Prototype application for vehicle tracking and speed estimation from dashcam
video.

## Requirements

- Python 3.11 or newer
- `uv` package manager

## Installation

```powershell
uv sync
```

Place the YOLO model file in the project root or pass its path with
`--model`.

## Tracking

Run the tracker and display the annotated video:

```powershell
uv run python model.py video1.mp4 --csv speeds.csv --output-video tracked.mp4
```

Press `q` to stop the preview. Use `--no-show` for headless processing.

To estimate speed in km/h, provide the number of pixels that correspond to
one meter in the road plane:

```powershell
uv run python model.py video1.mp4 --pixels-per-meter 20 --csv speeds.csv
```

The project CLI can also be started as a package:

```powershell
uv run detect-car-dash video1.mp4 --no-show --csv speeds.csv
```

## Speed Plot

Generate a chart for the longest tracks:

```powershell
uv run python plot_speed.py 000002.mp4 --csv speeds.csv --plot speed_plot.png
```

The CSV output contains `track_id`, `frame`, `speed_px_per_frame`, and
`speed_kmh`. Pixel speed is always recorded. The `speed_kmh` column remains
empty until `--pixels-per-meter` is supplied.