# Football Analytics System

## Overview

Football Analytics System is an end-to-end computer vision pipeline for football match analysis from broadcast video footage. The project combines object detection, multi-object tracking, team identification, homography-based pitch transformation, and tactical visualization to generate an annotated match video with a top-down tactical view.

The system detects players, goalkeepers, referees, and the ball, assigns players to teams based on jersey colors, projects object positions onto a normalized football pitch, and renders a tactical minimap alongside the original broadcast footage.

---

## Features

* Player, goalkeeper, referee, and ball detection
* Multi-object tracking with IDs
* Team assignment using jersey color analysis
* Pitch keypoint detection
* Dynamic homography estimation
* Projection of player and ball positions onto pitch coordinates
* Tactical top-down pitch visualization
* Modular and extensible architecture

---

## Pipeline

The processing pipeline consists of the following stages:

1. Video Loading
2. Object Detection and Tracking
3. Team Assignment
4. Pitch Keypoint Detection
5. Homography Estimation
6. Coordinate Transformation
7. Tactical Visualization
8. Video Rendering and Export

## Project Structure

```
│
├── main.py
│
├── config.py
|
├── tracking/
│   └── tracker.py
│
├── team_assignment/
│   └── team_assigner.py
│
├── transformation/
│   └── transformer.py
│
├── visualization/
│   └── renderer.py
│
├── utils/
│   └── video_utils.py
│
├── models/
│   ├── player_detection.pt
│   └── pitch_model.pt
│
├── data/
│   ├── input_game.mp4
│   └── final_output.mp4
│
├── requirements.txt
│
└── README.md
```

---

## Module Description

### main.py

The main orchestration script responsible for coordinating the complete pipeline.

Responsibilities:

* Load video frames
* Run object tracking
* Perform team assignment
* Compute pitch transformations
* Generate tactical visualizations
* Render final output video

---

### tracking/tracker.py

Detection and tracking module.

Responsibilities:

* Load the object detection model
* Detect players, goalkeepers, referees, and ball
* Maintain stable object identities across frames
* Store tracking information for later processing

Outputs:

```python
tracks["players"]
tracks["goalkeepers"]
tracks["referees"]
tracks["ball"]
```

---

### team_assignment/team_assigner.py

Team classification module.

Responsibilities:

* Extract player image crops
* Analyze jersey colors
* Cluster players into teams
* Store team assignments by track ID
* Provide team metadata for visualization

---

### transformation/transformer.py

Pitch coordinate transformation module.

Responsibilities:

* Detect pitch keypoints
* Match image coordinates with pitch coordinates
* Estimate homography matrices
* Transform player and ball positions to tactical coordinates
* Handle missing or unreliable keypoints

Output:

```python
pitch_position = [x, y]
```

where:

* x ranges from 0 to 105 meters
* y ranges from 0 to 68 meters

---

### visualization/renderer.py

Visualization module.

Responsibilities:

* Create a synthetic football pitch
* Draw players, goalkeepers, and the ball
* Render tactical views
* Blend tactical overlays with broadcast footage
* Generate visual outputs

---

### utils/video_utils.py

Utility functions for video processing.

Responsibilities:

* Video reading
* Video writing
* Frame manipulation
* Helper functions used across modules

---

## Installation

Clone the repository:

```bash
git clone https://github.com/AmirmohammadAbdol/Football-Analysis-with-YOLO.git
cd Football-Analysis-with-YOLO
```

Install required packages:

```bash
pip install -r requirements.txt
```

---

## Models

The project requires two trained YOLO models.

### Player Detection Model

```text
models/player_detection.pt
```

Used for detecting:

* Players
* Goalkeepers
* Referees
* Ball

### Pitch Keypoint Detection Model

```text
models/pitch_model.pt
```

Used for:

* Pitch landmark detection
* Homography estimation
* Coordinate transformation

---

## Usage

Place the input video in:

```text
data/input_game.mp4
```

Run the project:

```bash
pip install -r requirements.txt
python main.py
```

The output video will be saved to:

```text
data/final_output.mp4
```

---

## Example Output

The generated video includes:

* Player tracking IDs
* Team identification
* Ball tracking
* Goalkeeper and referee tracking
* Tactical minimap
* Homography-based player projection
* Tactical player positioning

![Frame example in the final_output.png](data/output_example.JPG)

---

## Technical Details

### Team Assignment

Players are assigned to teams using jersey color analysis. Representative colors are extracted from player crops and clustered into two groups corresponding to the competing teams.

### Homography Transformation

The system detects pitch landmarks and estimates a homography matrix that maps broadcast-view coordinates into normalized football pitch coordinates.

### Tactical View

Player, goalkeeper, and ball positions are projected onto a synthetic top-down football pitch to provide a tactical representation of the match.

---

## Current Limitations

* Team assignment depends on visible jersey colors.
* Occlusions may reduce tracking accuracy.
* Homography quality depends on pitch keypoint visibility.
* Camera motion and zoom can affect transformation accuracy.
* Tactical accuracy is limited by pitch keypoint detection quality.

---

## Future Improvements

* Centralized configuration file
* Player speed estimation
* Distance covered statistics
* Pass detection
* Ball possession analysis
* Formation recognition
* Heatmaps
* Expected Goals (xG)
* Expected Threat (xT)
* Event detection (passes, tackles, shots)

---

## Technologies Used

* Python
* OpenCV
* NumPy
* Ultralytics YOLO
* Scikit-learn
* Computer Vision
* Homography Estimation
* Multi-Object Tracking