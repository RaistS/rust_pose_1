# Python + Rust Pose Architecture (Real Time)

This project now supports real-time pose streaming:

`Python YOLO webcam -> WebSocket -> Rust server`

## 1) Run Rust server

```powershell
cd rust_pose_ws
cargo run
```

Default address: `ws://127.0.0.1:9001`

Optional custom address:

```powershell
$env:POSE_WS_ADDR="127.0.0.1:9100"
cargo run
```

## 2) Run Python pose producer

From project root:

```powershell
.\venv\Scripts\activate
python pose_webcam.py
```

Optional environment variables:

```powershell
$env:POSE_WS_URL="ws://127.0.0.1:9001"
$env:POSE_WS_ENABLED="1"
python pose_webcam.py
```

If WebSocket is disabled or server is down, camera/inference still runs locally.

## 3) Message protocol

Each Python frame sends JSON like:

```json
{
  "event": "pose_frame",
  "source": "python-yolo",
  "frame_id": 10,
  "ts_ms": 1760000000000,
  "image_width": 640,
  "image_height": 480,
  "people": [
    {
      "id": 0,
      "right_elbow_deg": 132.4,
      "keypoints": [
        { "idx": 6, "x": 120.5, "y": 200.2, "score": 0.93 },
        { "idx": 8, "x": 140.1, "y": 250.6, "score": 0.91 },
        { "idx": 10, "x": 170.9, "y": 290.4, "score": 0.88 }
      ]
    }
  ]
}
```

Rust parses the frame, re-computes right elbow angle from keypoints (6, 8, 10), and logs both values.

## 4) Install dependencies (Python)

```powershell
pip install -r requirements.txt
```
