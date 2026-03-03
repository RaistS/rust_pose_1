import json
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import websocket
except ImportError:
    websocket = None


def calcular_angulo(a, b, c):
    ba = a - b
    bc = c - b

    norma_ba = np.linalg.norm(ba)
    norma_bc = np.linalg.norm(bc)

    if norma_ba == 0 or norma_bc == 0:
        return 0.0

    cos_angulo = np.dot(ba, bc) / (norma_ba * norma_bc)
    cos_angulo = np.clip(cos_angulo, -1.0, 1.0)

    angulo = np.degrees(np.arccos(cos_angulo))
    return float(angulo)


class PoseWsClient:
    def __init__(self, url, enabled=True, reconnect_sec=2.0):
        self.url = url
        self.enabled = enabled and bool(websocket)
        self.reconnect_sec = reconnect_sec
        self.ws = None
        self.next_retry_at = 0.0

        if enabled and websocket is None:
            print("[WS] websocket-client no instalado. Envio WS desactivado.")

    def _connect(self):
        if not self.enabled:
            return

        now = time.time()
        if now < self.next_retry_at:
            return

        try:
            self.ws = websocket.create_connection(self.url, timeout=1.0)
            self.ws.settimeout(0.01)
            print(f"[WS] Conectado a {self.url}")
        except Exception as exc:
            self.ws = None
            self.next_retry_at = now + self.reconnect_sec
            print(f"[WS] No se pudo conectar ({exc}). Reintento en {self.reconnect_sec:.1f}s")

    def send_json(self, payload):
        if not self.enabled:
            return

        if self.ws is None:
            self._connect()

        if self.ws is None:
            return

        try:
            self.ws.send(json.dumps(payload, separators=(",", ":")))
        except Exception as exc:
            print(f"[WS] Error enviando frame ({exc}). Reconectando...")
            self.close()
            self.next_retry_at = time.time() + self.reconnect_sec

    def close(self):
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None


def score_at(confidences, idx):
    if confidences is None:
        return None
    if idx >= len(confidences):
        return None
    return float(confidences[idx])


print("Cargando modelo...")
model = YOLO("yolov8n-pose.pt")
print("Modelo cargado")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la camara")
    raise SystemExit(1)

print("Camara abierta")

ws_url = os.getenv("POSE_WS_URL", "ws://127.0.0.1:9001")
ws_enabled = os.getenv("POSE_WS_ENABLED", "1") == "1"
ws_client = PoseWsClient(url=ws_url, enabled=ws_enabled)

fps_every = max(1, int(os.getenv("POSE_FPS_EVERY", "30")))
fps_value = 0.0
fps_window_count = 0
fps_window_start = time.perf_counter()

frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo leer frame")
        break

    results = model(frame, verbose=False)
    annotated_frame = results[0].plot()

    payload = {
        "event": "pose_frame",
        "source": "python-yolo",
        "frame_id": frame_id,
        "ts_ms": int(time.time() * 1000),
        "image_width": int(frame.shape[1]),
        "image_height": int(frame.shape[0]),
        "people": [],
    }

    if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
        persona_xy = results[0].keypoints.xy[0].cpu().numpy()

        confidencias = None
        if getattr(results[0].keypoints, "conf", None) is not None:
            confidencias = results[0].keypoints.conf[0].cpu().numpy()

        hombro = persona_xy[6]
        codo = persona_xy[8]
        muneca = persona_xy[10]

        angulo_codo = calcular_angulo(hombro, codo, muneca)
        print(f"Angulo codo derecho: {angulo_codo:.2f}")

        cv2.putText(
            annotated_frame,
            f"Codo: {angulo_codo:.1f} deg",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        keypoints_payload = []
        for idx, punto in enumerate(persona_xy):
            keypoints_payload.append(
                {
                    "idx": int(idx),
                    "x": float(punto[0]),
                    "y": float(punto[1]),
                    "score": score_at(confidencias, idx),
                }
            )

        payload["people"].append(
            {
                "id": 0,
                "right_elbow_deg": float(angulo_codo),
                "keypoints": keypoints_payload,
            }
        )

    ws_client.send_json(payload)
    frame_id += 1

    fps_window_count += 1
    if fps_window_count >= fps_every:
        now = time.perf_counter()
        elapsed = max(now - fps_window_start, 1e-9)
        fps_value = fps_window_count / elapsed
        print(f"[FPS] {fps_value:.2f} (cada {fps_every} frames)")
        fps_window_count = 0
        fps_window_start = now

    cv2.putText(
        annotated_frame,
        f"FPS: {fps_value:.1f}",
        (50, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2,
    )

    cv2.imshow("YOLO Pose", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

ws_client.close()
cap.release()
cv2.destroyAllWindows()
