"""
client.py — Sign Language Capture Client
Captures webcam, runs MediaPipe keypoint extraction locally (fast!),
sends keypoint sequences to the server via WebSocket, and displays
results in an OpenCV window.

Usage:
    1. Start the server first:  python server.py
    2. Open browser at:         http://localhost:8000
    3. Run this client:         python client.py
"""

import asyncio
import json
import cv2
import numpy as np
import mediapipe as mp
import websockets
import threading
import queue
import time

# ─── Config ──────────────────────────────────────────────────────────────────
SERVER_URI       = "ws://localhost:8000/ws/predict"
CAMERA_INDEX     = 0
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480
SEQUENCE_LENGTH  = 30       # Frames per prediction window
PREDICT_EVERY_N  = 2        # Run inference every N frames (reduce server load)
CONFIDENCE_THRESHOLD = 0.55
HAND_GRACE_FRAMES    = 5    # Keep sequence alive N frames after hand loss
IDLE_CLEAR_FRAMES    = 60   # Clear sentence after this many idle frames

# ─── MediaPipe Setup ─────────────────────────────────────────────────────────
mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

# ─── Shared State Between Threads ────────────────────────────────────────────
send_queue   = queue.Queue(maxsize=3)   # Keypoint batches to send
result_lock  = threading.Lock()
latest_result = {
    "sign": None,
    "confidence": 0.0,
    "all_probs": {},
    "above_threshold": False,
}
ws_connected = threading.Event()        # Signals that WS is connected


# ─── Helper Functions ─────────────────────────────────────────────────────────
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def extract_keypoints(results):
    pose = (
        np.array([[r.x, r.y, r.z, r.visibility] for r in results.pose_landmarks.landmark]).flatten()
        if results.pose_landmarks else np.zeros(33 * 4)
    )
    lh = (
        np.array([[r.x, r.y, r.z] for r in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks else np.zeros(21 * 3)
    )
    rh = (
        np.array([[r.x, r.y, r.z] for r in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks else np.zeros(21 * 3)
    )
    return np.concatenate([pose, lh, rh])   # 258 features


def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
    )
    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
    )
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
    )


# ─── Async WebSocket Sender/Receiver (runs in background thread) ─────────────
async def _ws_loop():
    global latest_result
    print(f"🔌 Connecting to server at {SERVER_URI} ...")
    while True:
        try:
            async with websockets.connect(
                SERVER_URI,
                ping_interval=5,
                ping_timeout=10,
                max_size=10 * 1024 * 1024,  # 10MB max message
            ) as ws:
                ws_connected.set()
                print("✅ Connected to server!")

                async def _sender():
                    loop = asyncio.get_event_loop()
                    while True:
                        try:
                            batch = await loop.run_in_executor(
                                None, lambda: send_queue.get(timeout=0.5)
                            )
                            await ws.send(json.dumps({
                                "sequence": batch["data"],
                                "frame_id": batch["frame_id"],
                            }))
                        except queue.Empty:
                            pass
                        except asyncio.CancelledError:
                            break

                async def _receiver():
                    global latest_result
                    async for message in ws:
                        data = json.loads(message)
                        if "sign" in data:
                            with result_lock:
                                latest_result = data

                await asyncio.gather(_sender(), _receiver())

        except (websockets.ConnectionClosed, OSError, Exception) as e:
            ws_connected.clear()
            print(f"⚠️  Connection lost: {e}. Retrying in 2s...")
            await asyncio.sleep(2)


def _run_ws_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(_ws_loop())


# Start WebSocket thread
ws_thread = threading.Thread(target=_run_ws_thread, daemon=True)
ws_thread.start()


# ─── OpenCV Display Helpers ───────────────────────────────────────────────────
def draw_rounded_rect(img, x1, y1, x2, y2, color, alpha=0.5):
    """Draw a semi-transparent filled rectangle."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def get_confidence_color(conf):
    if conf > 0.75:
        return (0, 230, 100)    # Green — high confidence
    elif conf > CONFIDENCE_THRESHOLD:
        return (0, 210, 255)    # Cyan — medium
    else:
        return (60, 60, 220)    # Blue-red — low


# ─── Main Capture Loop ────────────────────────────────────────────────────────
sequence        = []
sentence        = []
frame_count     = 0
idle_frames     = 0
hand_lost_ctr   = 0

fps_timer  = time.time()
fps_frames = 0
fps_val    = 0

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # Minimize camera buffer lag

print("📷 Camera started. Press 'q' to quit.")
print("   Waiting for server connection...\n")

with mp_holistic.Holistic(
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
    model_complexity=1,
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        fps_frames  += 1

        # ── FPS Calculation ─────────────────────────────────────────────────
        elapsed = time.time() - fps_timer
        if elapsed >= 0.5:
            fps_val    = fps_frames / elapsed
            fps_frames = 0
            fps_timer  = time.time()

        # ── MediaPipe Detection ──────────────────────────────────────────────
        image, results = mediapipe_detection(frame, holistic)
        draw_landmarks(image, results)

        hand_detected = (
            results.left_hand_landmarks is not None or
            results.right_hand_landmarks is not None
        )

        # ── Keypoint Extraction & Queuing ────────────────────────────────────
        if hand_detected:
            idle_frames    = 0
            hand_lost_ctr  = 0
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]

            if len(sequence) == SEQUENCE_LENGTH and frame_count % PREDICT_EVERY_N == 0:
                try:
                    send_queue.put_nowait({
                        "data":     [kp.tolist() for kp in sequence],
                        "frame_id": frame_count,
                    })
                except queue.Full:
                    pass  # Drop frame — server is busy, keep capturing
        else:
            hand_lost_ctr += 1
            idle_frames   += 1
            if hand_lost_ctr > HAND_GRACE_FRAMES:
                sequence = []
            if idle_frames > IDLE_CLEAR_FRAMES:
                sentence = []
                with result_lock:
                    latest_result = {
                        "sign": None, "confidence": 0.0,
                        "all_probs": {}, "above_threshold": False,
                    }

        # ── Read Latest Result ────────────────────────────────────────────────
        with result_lock:
            result = latest_result.copy()

        sign       = result.get("sign")
        conf       = result.get("confidence", 0.0)
        all_probs  = result.get("all_probs", {})
        above_thr  = result.get("above_threshold", False)

        # Append confirmed sign to sentence
        if sign and above_thr and hand_detected:
            if not sentence or sentence[-1] != sign:
                sentence.append(sign)
        if len(sentence) > 5:
            sentence = sentence[-5:]

        # ── Draw Dark Overlay UI ─────────────────────────────────────────────
        # Top bar background
        draw_rounded_rect(image, 0, 0, FRAME_WIDTH, 50, (10, 10, 20), alpha=0.85)

        # Sentence / history
        sentence_text = "  ".join(sentence) if sentence else ""
        cv2.putText(image, sentence_text, (10, 34),
                    cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 1, cv2.LINE_AA)

        # FPS top-right
        connected = ws_connected.is_set()
        status_color = (0, 200, 80) if connected else (60, 60, 220)
        status_label = f"SERVER  FPS:{fps_val:.0f}"
        cv2.putText(image, status_label, (FRAME_WIDTH - 175, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 1, cv2.LINE_AA)
        # Dot indicator
        dot_color = (0, 220, 80) if connected else (80, 80, 220)
        cv2.circle(image, (FRAME_WIDTH - 185, 27), 5, dot_color, -1)

        # Main prediction area
        if hand_detected and sign:
            color = get_confidence_color(conf)
            # Large sign label
            draw_rounded_rect(image, 0, 60, 360, 140, (10, 10, 20), alpha=0.7)
            cv2.putText(image, sign.upper(), (12, 115),
                        cv2.FONT_HERSHEY_DUPLEX, 1.8, color, 3, cv2.LINE_AA)
            cv2.putText(image, f"{conf:.0%} confidence", (12, 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

            # Confidence bars (left side, below landmark area)
            if all_probs:
                bar_bg_h = len(all_probs) * 24 + 10
                draw_rounded_rect(image, 0, FRAME_HEIGHT - bar_bg_h - 5,
                                  200, FRAME_HEIGHT, (10, 10, 20), alpha=0.75)
                by = FRAME_HEIGHT - bar_bg_h + 5
                for action, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
                    is_top = (action == sign)
                    bar_w = int(prob * 150)
                    bclr  = (0, 200, 80) if is_top else (70, 70, 90)
                    cv2.rectangle(image, (5, by), (5 + bar_w, by + 14), bclr, -1)
                    cv2.rectangle(image, (5, by), (5 + 150, by + 14), (180, 180, 180), 1)
                    lbl = f"{action}: {prob:.0%}"
                    cv2.putText(image, lbl, (160, by + 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
                    by += 22

        elif hand_detected:
            draw_rounded_rect(image, 0, 60, 360, 110, (10, 10, 20), alpha=0.7)
            pct = int((len(sequence) / SEQUENCE_LENGTH) * 100)
            cv2.putText(image, f"Collecting... {pct}%", (12, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 180, 255), 2, cv2.LINE_AA)
            # Progress bar
            bar_w = int((len(sequence) / SEQUENCE_LENGTH) * 300)
            cv2.rectangle(image, (10, 100), (310, 106), (60, 60, 60), -1)
            cv2.rectangle(image, (10, 100), (10 + bar_w, 106), (0, 180, 255), -1)

        else:
            draw_rounded_rect(image, 0, 60, 380, 100, (10, 10, 20), alpha=0.6)
            cv2.putText(image, "Show a sign to begin", (12, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 140), 2, cv2.LINE_AA)

        cv2.imshow("Sign Language Detection — Server Mode", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print("\n👋 Client stopped.")
