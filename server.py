"""
server.py — Sign Language Detection Server
Receives keypoint sequences from the Python capture client via WebSocket,
runs LSTM inference, and broadcasts predictions to browser display clients.

Usage:
    python server.py
    Then open http://localhost:8000 in your browser.
    Then run: python client.py
"""

import os
import json
import asyncio
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pathlib import Path
import uvicorn

# ─── Load Model & Actions ────────────────────────────────────────────────────
MODEL_PATH = "action.h5"
ACTIONS_PATH = "actions.npy"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Please train first.")

actions = np.load(ACTIONS_PATH) if os.path.exists(ACTIONS_PATH) else np.array(["hello", "thanks", "iloveyou"])
model = load_model(MODEL_PATH)

# Warm up model to eliminate first-call latency
_dummy = tf.convert_to_tensor(np.zeros((1, 30, 258), dtype=np.float32))
_ = model(_dummy, training=False)

print(f"\n✅ Model loaded successfully!")
print(f"📋 Actions ({len(actions)}): {list(actions)}")
print(f"🌐 Starting server at http://localhost:8000\n")

# ─── FastAPI App ─────────────────────────────────────────────────────────────
app = FastAPI(title="Sign Language Detection Server")

# Serve static files (the web UI)
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Connected display clients (browsers watching the dashboard)
display_clients: set[WebSocket] = set()


@app.get("/")
async def get_index():
    """Serve the web dashboard."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>index.html not found in /static</h1>")


@app.get("/actions")
async def get_actions():
    """Return the list of detectable signs (for the UI)."""
    return {"actions": list(actions)}


# ─── Broadcast to all browser display clients ─────────────────────────────────
async def broadcast(data: dict):
    disconnected = set()
    payload = json.dumps(data)
    for ws in list(display_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            disconnected.add(ws)
    display_clients.difference_update(disconnected)


# ─── WebSocket: Python Capture Client → Server ───────────────────────────────
@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket):
    """Receives keypoint sequences, runs inference, returns + broadcasts predictions."""
    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    print(f"📡 Capture client connected from {client_host}")

    smoothed_res = None
    SMOOTH_ALPHA = 0.25  # EMA smoothing factor
    THRESHOLD = 0.55     # Minimum confidence to report

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)

            sequence = np.array(data["sequence"], dtype=np.float32)  # Expected: (30, 258)

            if sequence.shape != (30, 258):
                await websocket.send_text(json.dumps({"error": f"Bad shape: {sequence.shape}"}))
                continue

            # LSTM Inference (fastest path: direct model call, no model.predict())
            input_tensor = tf.convert_to_tensor(sequence[np.newaxis])  # (1, 30, 258)
            raw_res = model(input_tensor, training=False)[0].numpy()

            # Exponential moving average smoothing — reduces flicker
            if smoothed_res is None:
                smoothed_res = raw_res.copy()
            else:
                smoothed_res = SMOOTH_ALPHA * raw_res + (1 - SMOOTH_ALPHA) * smoothed_res

            best_idx = int(np.argmax(smoothed_res))
            confidence = float(smoothed_res[best_idx])
            detected_sign = str(actions[best_idx])

            result = {
                "sign": detected_sign if confidence >= THRESHOLD else None,
                "confidence": round(confidence, 4),
                "all_probs": {
                    str(a): round(float(p), 4)
                    for a, p in zip(actions, smoothed_res)
                },
                "frame_id": data.get("frame_id", 0),
                "above_threshold": confidence >= THRESHOLD,
            }

            # Send prediction back to capture client
            await websocket.send_text(json.dumps(result))

            # Broadcast to all browser display clients
            if display_clients:
                await broadcast(result)

    except WebSocketDisconnect:
        print(f"📡 Capture client disconnected")
        # Reset smoothing when client disconnects
        smoothed_res = None
    except Exception as e:
        print(f"⚠️  Error in predict socket: {e}")


# ─── WebSocket: Browser Display Client ───────────────────────────────────────
@app.websocket("/ws/display")
async def ws_display(websocket: WebSocket):
    """Browser clients connect here to receive live predictions."""
    await websocket.accept()
    display_clients.add(websocket)
    n = len(display_clients)
    print(f"🖥️  Browser display connected ({n} viewer{'s' if n != 1 else ''})")

    # Send current list of actions on connect
    await websocket.send_text(json.dumps({
        "type": "init",
        "actions": list(actions)
    }))

    try:
        while True:
            # Just keep the connection alive; browser sends pings
            await asyncio.wait_for(websocket.receive_text(), timeout=30)
    except (WebSocketDisconnect, asyncio.TimeoutError):
        display_clients.discard(websocket)
        n = len(display_clients)
        print(f"🖥️  Browser display disconnected ({n} viewer{'s' if n != 1 else ''} remaining)")


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="warning",   # Reduce uvicorn noise
        access_log=False,
    )
