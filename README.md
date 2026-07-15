# ✋ Real-Time Multi-Hand Finger Counter
 
A real-time computer vision application that detects up to **6 hands simultaneously** and counts extended fingers using an **angle-based, rotation-invariant algorithm** — built with MediaPipe Hand Landmarker and OpenCV.
 
---
 
## 🎯 Overview
 
Most finger-counting tutorials use a distance-based heuristic (comparing fingertip distance to the wrist), which breaks down when the hand rotates or tilts relative to the camera. This project instead measures the **joint angle** of each finger, which stays reliable regardless of hand orientation.
 
## ✨ Features
 
- 🖐️ Tracks **up to 6 hands** at once (`num_hands=6`)
- 📐 **Angle-based finger detection** — robust to hand rotation and tilt, unlike distance-based methods
- 🎯 Tunable detection / presence / tracking confidence thresholds for different lighting and motion conditions
- 🧠 **Temporal smoothing** (majority vote over recent frames) to prevent the finger count from flickering between values
- 🔵 Cyan landmark visualization overlaid on the live camera feed
- 🔤 On-screen finger and hand counts displayed as **English words** (e.g. `ONE`, `TWO`) instead of digits
- ⚡ Runs in real time on a standard webcam feed
## 🛠️ Tech Stack
 
| Component | Purpose |
|---|---|
| Python | Core language |
| [MediaPipe Tasks API](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Hand landmark detection (`hand_landmarker.task` model) |
| OpenCV | Camera capture, drawing, and display |
| `math` / `collections` | Vector/angle math and frame-history smoothing |
 
## 📁 Project Structure
 
```
.
├── app.py                  # Main application
├── hand_landmarker.task    # MediaPipe hand landmark model
└── README.md
```
 
## 🚀 Getting Started
 
### Prerequisites
 
```bash
pip install opencv-python mediapipe
```
 
### Run
 
```bash
python app.py
```
 
Press **q**, or close the window, to exit.
 
> Make sure `hand_landmarker.task` is in the same directory as `app.py` (or update `model_asset_path` in the script).
 
## ⚙️ How It Works
 
### 1. Hand Landmark Detection
Each frame is passed to MediaPipe's `HandLandmarker` in `VIDEO` running mode, returning 21 3D landmarks per detected hand (up to 6 hands).
 
### 2. Finger State via Joint Angle
For each finger, three landmarks are used — **base (MCP)**, **middle joint**, and **tip**:
 
```python
def calculate_angle(a, b, c):
    # Angle at point b, between vectors b->a and b->c
    ...
```
 
- Angle **≈ 180°** → the three points form a near-straight line → finger is **extended**
- Angle **noticeably smaller** → the joint is bent → finger is **folded**
This is orientation-invariant: it doesn't matter if the palm faces the camera, faces away, or the hand is rotated — the joint's bend is measured directly in 3D space.
 
```python
fingers = [
    (2, 3, 4),     # Thumb
    (5, 6, 8),     # Index
    (9, 10, 12),   # Middle
    (13, 14, 16),  # Ring
    (17, 18, 20),  # Pinky
]
```
 
A finger counts as extended when its angle exceeds `FINGER_ANGLE_THRESHOLD` (default `160°`).
 
### 3. Temporal Smoothing
Raw per-frame counts can flicker by ±1 due to landmark jitter. A rolling window (`deque`, last 5 frames) takes the most frequent value (`Counter.most_common`) before displaying it, producing a stable reading.
 
### 4. Display
Both the finger count and hand count are converted from integers to English words (`ONE`, `TWO`, `THREE`, …) via a lookup dictionary, and rendered on the live feed alongside cyan landmark markers.
 
## 🔧 Tuning
 
| Parameter | Location | Effect |
|---|---|---|
| `min_hand_detection_confidence` / `min_hand_presence_confidence` / `min_tracking_confidence` | `HandLandmarkerOptions` | Lower = more sensitive hand detection, higher = fewer false positives |
| `FINGER_ANGLE_THRESHOLD` | `count_fingers()` | Lower = more lenient (counts partially-extended fingers), higher = stricter |
| `SMOOTHING_WINDOW` | main loop | Larger = smoother but slightly slower to react; smaller = more responsive but more flicker |
 
## 🔮 Future Improvements
 
- [ ] Gesture recognition (e.g. thumbs up, peace sign, OK sign)
- [ ] Left/right hand distinction and per-hand finger breakdown
- [ ] Export hand-state as a stream (WebSocket/API) for downstream applications
- [ ] Configurable thresholds via CLI arguments or a config file
## 👤 Author
 
**Mohamed Marof**
- GitHub: [github.com/mohamedmarof](https://github.com/mohamedmarof)
- LinkedIn: [linkedin.com/in/mohamed-marof](https://linkedin.com/in/mohamed-marof)
---
 
⭐ If you found this useful, consider starring the repo!
