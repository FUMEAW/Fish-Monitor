import sys
sys.path.insert(0, "/app")
import threading
import time
import cv2
import os
import sqlite3
from flask import Flask, Response, jsonify, request, redirect, url_for
from arduino.app_utils import App, Bridge
from bricks.ncnn_model_loader import CustomDetect

app = Flask(__name__, static_folder="static")

# ── Class map ─────────────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "Largemouth Bass",
    1: "Rock Bass",
    2: "Smallmouth Bass",
    3: "Striped Bass",
    4: "Black Bass",
}

# ── SQLite database ───────────────────────────────────────────────────────────
DB_PATH = "/app/python/lake_monitor.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pressure_log (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            pressure  REAL NOT NULL
        )
    """)
    conn.execute("DELETE FROM pressure_log WHERE timestamp < ?", (time.time() - 86400,))
    conn.commit()
    conn.close()

init_db()

def log_pressure(hpa):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO pressure_log (timestamp, pressure) VALUES (?, ?)", (time.time(), hpa))
    conn.execute("DELETE FROM pressure_log WHERE timestamp < ?", (time.time() - 86400,))
    conn.commit()
    conn.close()

def get_pressure_history(hours=3):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT timestamp, pressure FROM pressure_log WHERE timestamp > ? ORDER BY timestamp ASC",
        (time.time() - hours * 3600,)
    ).fetchall()
    conn.close()
    return rows

def analyse_pressure_trend():
    """
    Thresholds sourced from:
    - https://inthespread.com/blog/weather-patterns-fishing-how-barometric-pressure-affects-fish-behavior-346
    - https://inthespread.com/blog/barometric-pressure-saltwater-fishing-science-behind-the-bite-394
    - https://tempest.earth/resources/barometric-pressure-and-fishing/

    Absolute pressure ranges (converted from inHg):
      > 1029 hPa (>30.40 inHg): High pressure — fish deep/lethargic
      1005–1029 hPa (29.70–30.40 inHg): Normal range — best feeding
      < 1005 hPa (<29.70 inHg): Low pressure — erratic but active as system approaches
      < 980 hPa: Severe storm — fish inactive

    Rate of change over 3h (converted from inHg):
      Rapid fall  > 5.1 hPa/3h  (>0.15 inHg/3h): Feeding frenzy window
      Moderate fall 2.7–5.1 hPa (0.08–0.15 inHg/3h): Good fishing
      Slow change  < 2.7 hPa    (<0.08 inHg/3h): Stable, normal feeding
      Moderate rise 2.7–5.1 hPa: Fish moving deeper, slowing down
      Rapid rise  > 5.1 hPa/3h: Post-front, fish lethargic 12–48h
    """
    rows_3h = get_pressure_history(3)
    rows_1h = get_pressure_history(1)

    result = {
        "trend": "unknown",
        "change_3h": 0.0,
        "change_1h": 0.0,
        "fishing_state": "unknown",
        "advice": "Collecting pressure history — please wait a few minutes…",
        "history": [{"t": r[0], "p": round(r[1], 2)} for r in rows_3h],
        "current": None,
    }

    if rows_3h:
        result["current"] = round(rows_3h[-1][1], 2)

    if len(rows_3h) >= 2:
        result["change_3h"] = round(rows_3h[-1][1] - rows_3h[0][1], 2)

    if len(rows_1h) >= 2:
        result["change_1h"] = round(rows_1h[-1][1] - rows_1h[0][1], 2)

    current = result["current"]
    change_3h = result["change_3h"]

    # Need at least a few readings for a meaningful trend
    if len(rows_3h) < 3:
        result["trend"] = "unknown"
        result["fishing_state"] = "unknown"
        return result

    # ── Absolute pressure override ────────────────────────────────────────────
    # Severe storm — fish inactive regardless of trend
    if current and current < 980:
        result["trend"] = "stable" if abs(change_3h) < 2.7 else ("falling" if change_3h < 0 else "rising")
        result["fishing_state"] = "poor"
        result["advice"] = (
            "⛈️ Severe low pressure — active storm system present. "
            "Fish are inactive and deep. Stay off the lake."
        )
        return result

    # High pressure — fish deep and lethargic
    if current and current > 1029:
        result["trend"] = "stable" if abs(change_3h) < 2.7 else ("falling" if change_3h < 0 else "rising")
        result["fishing_state"] = "fair"
        result["advice"] = (
            "🔵 High pressure — fish are deep and selective. "
            "Use smaller presentations and slower retrieves. Best windows are early morning and late evening."
        )
        return result

    # ── Rate of change classification ─────────────────────────────────────────
    if change_3h < -5.1:
        result["trend"] = "rapid_fall"
        result["fishing_state"] = "feeding_frenzy"
        result["advice"] = (
            "⚡ FEEDING FRENZY — Rapid pressure drop signals an incoming front. "
            "Fish are gorging aggressively. Use fast, loud lures (buzzbaits, crankbaits). "
            "This window closes when the front arrives."
        )
    elif change_3h < -2.7:
        result["trend"] = "falling"
        result["fishing_state"] = "good"
        result["advice"] = (
            "📉 Falling pressure — bass moving shallower and actively feeding. "
            "Try topwater and shallow presentations. Good window — get out now."
        )
    elif change_3h < -0.5:
        result["trend"] = "falling"
        result["fishing_state"] = "good"
        result["advice"] = (
            "📉 Slowly falling pressure — fish are comfortable and feeding normally. "
            "Standard presentations work well. Reliable conditions for Lake St. George."
        )
    elif change_3h > 5.1:
        result["trend"] = "rapid_rise"
        result["fishing_state"] = "poor"
        result["advice"] = (
            "📈 Rapid pressure rise — post-storm recovery. Bass are lethargic and deep. "
            "Expect 12–48h before active feeding resumes. Use slow finesse tactics near deep structure."
        )
    elif change_3h > 2.7:
        result["trend"] = "rising"
        result["fishing_state"] = "fair"
        result["advice"] = (
            "📈 Rising pressure — fish moving deeper and slowing down. "
            "Switch to finesse techniques (drop shot, Ned rig). Target deep structure."
        )
    elif change_3h > 0.5:
        result["trend"] = "rising"
        result["fishing_state"] = "fair"
        result["advice"] = (
            "📈 Slowly rising pressure — fishing is fair. Fish are still feeding but becoming "
            "more selective. Slower presentations near bottom structure recommended."
        )
    else:
        result["trend"] = "stable"
        result["fishing_state"] = "good"
        result["advice"] = (
            "➡️ Stable pressure — normal, predictable feeding patterns. "
            "Fish are comfortable at their preferred depths. "
            "Focus on known structure for Lake St. George bass."
        )

    return result

# ── Shared state ──────────────────────────────────────────────────────────────
state = {
    "temperature": "--",
    "tds":          "--",
    "pressure":     "--",
    "detections":   [],
    "frame":        None,
    "source":       "camera",
    "tally":        {},
    "tally_date":   None,
    "pressure_analysis": {},
    "lock":         threading.Lock(),
}

tracker_state = {
    "tracks":       {},
    "next_id":      0,
    "lost_timeout": 2.0,
}

CustomDetect.setup("/app/python/best_ncnn_model")
detector = CustomDetect._instance
VIDEO_PATH = None

# ── Sensor polling ────────────────────────────────────────────────────────────
last_pressure_log = 0
PRESSURE_LOG_INTERVAL = 120

def poll_sensors():
    global last_pressure_log
    while True:
        try:
            result = Bridge.call("getSensorData")
            if result:
                parts = result.split(",")
                if len(parts) == 3:
                    pressure_val = float(parts[2]) if parts[2] not in ("--", "0.00") else None
                    now = time.time()
                    if pressure_val and pressure_val > 900 and (now - last_pressure_log) >= PRESSURE_LOG_INTERVAL:
                        log_pressure(pressure_val)
                        last_pressure_log = now
                    analysis = analyse_pressure_trend()
                    with state["lock"]:
                        state["temperature"]       = parts[0]
                        state["tds"]               = parts[1]
                        state["pressure"]          = parts[2]
                        state["pressure_analysis"] = analysis
        except Exception as e:
            print(f"Sensor poll error: {e}")
        time.sleep(1)

sensor_thread = threading.Thread(target=poll_sensors, daemon=True)
sensor_thread.start()

# ── Vision thread ─────────────────────────────────────────────────────────────
def vision_loop():
    global VIDEO_PATH
    while True:
        if VIDEO_PATH:
            detection_generator = detector.process_video_file(VIDEO_PATH)
        else:
            detector.launch_camera()
            detection_generator = detector.objects()

        for detections in detection_generator:
            ret, frame = detector.cap.read()
            if not ret:
                if VIDEO_PATH:
                    detector.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            for det in detections:
                x1, y1, x2, y2 = det["box"]
                label = CLASS_NAMES.get(det["class"], f"Class {det['class']}")
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(frame, f"{label} {det['score']:.2f}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)

            _, buf  = cv2.imencode(".jpg", frame)
            encoded = buf.tobytes()
            enriched = [{"box": d["box"], "class": d["class"], "name": CLASS_NAMES.get(d["class"], f"Class {d['class']}"), "score": d["score"]} for d in detections]

            today = time.strftime("%Y-%m-%d")
            with state["lock"]:
                state["frame"]      = encoded
                state["detections"] = enriched
                state["source"]     = "video" if VIDEO_PATH else "camera"
                if state["tally_date"] != today:
                    state["tally"]      = {}
                    state["tally_date"] = today

            now = time.time()
            current_centroids = [(((d["box"][0]+d["box"][2])//2), ((d["box"][1]+d["box"][3])//2), d["name"]) for d in enriched]
            unmatched = list(range(len(current_centroids)))

            for track_id, track in tracker_state["tracks"].items():
                if not unmatched: break
                tx, ty = track["centroid"]
                best_idx, best_dist = None, float("inf")
                for i in unmatched:
                    cx, cy, name = current_centroids[i]
                    if name != track["name"]: continue
                    dist = ((cx-tx)**2 + (cy-ty)**2)**0.5
                    if dist < best_dist and dist < 80:
                        best_dist, best_idx = dist, i
                if best_idx is not None:
                    cx, cy, name = current_centroids[best_idx]
                    track["centroid"] = (cx, cy)
                    track["last_seen"] = now
                    unmatched.remove(best_idx)

            for i in unmatched:
                cx, cy, name = current_centroids[i]
                tid = tracker_state["next_id"]
                tracker_state["next_id"] += 1
                tracker_state["tracks"][tid] = {"name": name, "centroid": (cx, cy), "last_seen": now, "counted": False}

            new_counts = {}
            for tid, track in list(tracker_state["tracks"].items()):
                if not track["counted"]:
                    track["counted"] = True
                    new_counts[track["name"]] = new_counts.get(track["name"], 0) + 1
            if new_counts:
                with state["lock"]:
                    for name, count in new_counts.items():
                        state["tally"][name] = state["tally"].get(name, 0) + count

            lost = [tid for tid, t in list(tracker_state["tracks"].items()) if now - t["last_seen"] > tracker_state["lost_timeout"]]
            for tid in lost:
                del tracker_state["tracks"][tid]

        if detector.cap: detector.cap.release()
        if not VIDEO_PATH: time.sleep(2)

vision_thread = threading.Thread(target=vision_loop, daemon=True)
vision_thread.start()

# ── Flask routes ──────────────────────────────────────────────────────────────
def generate_frames():
    while True:
        with state["lock"]:
            frame = state["frame"]
        if frame:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.033)

@app.route("/")
def index(): return app.send_static_file("index.html")

@app.route("/feed")
def feed(): return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/data")
def data():
    with state["lock"]:
        return jsonify({
            "temperature": state["temperature"], "tds": state["tds"],
            "pressure": state["pressure"], "detections": state["detections"],
            "source": state["source"], "tally": state["tally"],
            "tally_date": state["tally_date"], "pressure_analysis": state["pressure_analysis"],
        })

@app.route("/upload_video", methods=["POST"])
def upload_video():
    global VIDEO_PATH
    if "video_file" in request.files:
        f = request.files["video_file"]
        if f.filename:
            save_path = os.path.join("/tmp", f.filename)
            f.save(save_path)
            VIDEO_PATH = save_path
    return redirect(url_for("index"))

@app.route("/reset_camera", methods=["POST"])
def reset_camera():
    global VIDEO_PATH
    VIDEO_PATH = None
    return redirect(url_for("index"))

@app.route("/reset_tally", methods=["POST"])
def reset_tally():
    with state["lock"]: state["tally"] = {}
    return jsonify({"ok": True})

flask_thread = threading.Thread(target=lambda: app.run(host="0.0.0.0", port=5000, threaded=True), daemon=True)
flask_thread.start()
App.run()
