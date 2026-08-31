# Soccer Computer Vision Analysis System

This project demonstrates how to build a complete soccer analysis system using machine learning and computer vision techniques. The system detects and tracks players, referees, and the ball, assigning players to teams based on jersey colors, and calculates real-world metrics such as player speed and distance covered.

The project combines models like YOLO, classical computer vision techniques, and custom-trained models to solve real-world sports analytics problems.

# Features

- Object detection using a custom-trained YOLO  model
- Object tracking across video frames using interpolation
- Team assignment using KMeans clustering on jersey colors
- Camera motion estimation using optical flow
- Perspective transformation to map pixel movement to real-world distance
- Player metrics: Ball control, speed and total distance covered

# System pipeline

Object Detection -> Object Tracking -> Team Classification -> Camera Motion Compensation -> Perspective Transformation -> Player Metrics Calculation

# Training the model

For object detection, the out-of-the-box YOLOv8 model is not good enough for analysis, as it often labels people and objects on the sideline which are not involved in the match. Furthermore, it cannot distinguish between referees and players.

That is why I trained a custom YOLO model using a labeled soccer image dataset from Roboflow: https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1

Training was done on Google Colaboratory, with 100 epochs

# Usage

Install dependencies (Python 3.11+ recommended) and run the pipeline:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Analyze the bundled sample clip
python main.py

# Or run on your own video with custom settings
python main.py --input path/to/match.mp4 --output annotated.mp4 --device mps
```

The output frame rate and speed metrics are auto-detected from the source video.
Run `python main.py --help` for all options:

| Flag | Default | Description |
|---|---|---|
| `-i, --input` | sample clip | Input match video |
| `-o, --output` | `output_videos/output_video.mp4` | Annotated output |
| `-m, --model` | `models/best.pt` | YOLO detector weights |
| `--conf` | `0.1` | Detection confidence threshold |
| `--batch-size` | `20` | Frames per inference batch |
| `--device` | `auto` | `cpu` / `mps` / `cuda` / `auto` |
| `--no-cache` | off | Recompute instead of using cached stubs |
| `--fps` | auto | Override the auto-detected frame rate |

# Libraries

The following libraries were used in the project:

- ultralytics
- supervision
- OpenCV
- NumPy
- Matplotlib
- Pandas



