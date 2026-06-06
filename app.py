import os
import re
import time

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    stream_with_context,
    url_for,
)

from backend.camera import CameraThread
from backend.predictor import Predictor
from backend.sign_session import SignSession, save_session_json
from backend.speech import SpeechEngine
from utils.config import Config

_BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(_BASE, "frontend"),
    static_folder=os.path.join(_BASE, "frontend"),
    static_url_path="/frontend",
)
app.secret_key = Config.SECRET_KEY
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,
)

_WAITING_JPEG: bytes | None = None


def _waiting_jpeg_bytes() -> bytes:
    global _WAITING_JPEG
    if _WAITING_JPEG is not None:
        return _WAITING_JPEG
    import cv2
    import numpy as np

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.putText(
        img,
        "SYNCING CAMERA...",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 220, 255),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    _WAITING_JPEG = buf.tobytes() if ok else b""
    return _WAITING_JPEG


camera_thread = None
predictor = Predictor()
speech_engine = SpeechEngine()
current_status = "idle"


def _finalize_camera_session() -> str | None:
    """Stop camera if running, persist session JSON, return report session id."""
    global camera_thread, current_status
    report_id = None
    if camera_thread is None:
        return None
    if not camera_thread.is_alive():
        camera_thread = None
        current_status = "idle"
        return None
    try:
        sess = camera_thread.sign_session
        camera_thread.stop()
        camera_thread.join(timeout=4.0)
        payload = sess.finalize()
        save_session_json(payload)
        report_id = payload["id"]
    except Exception as e:
        print(f"[app] finalize session error: {e}")
    finally:
        camera_thread = None
        current_status = "idle"
    return report_id


@app.route("/")
def index():
    if "logged_in" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", username=session.get("username", "User"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")

        if predictor.authenticate_user(username, password):
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("index"))
        return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")


@app.route("/logout")
def logout():
    report_id = _finalize_camera_session()
    session.clear()
    if report_id:
        return redirect(url_for("session_report", sid=report_id))
    return redirect(url_for("login"))


@app.route("/api/start_camera", methods=["GET", "POST"])
def start_camera():
    global camera_thread, current_status
    if camera_thread is None or not camera_thread.is_alive():
        sig = SignSession()
        camera_thread = CameraThread(predictor, speech_engine, sig)
        camera_thread.start()
        current_status = "detecting"
        # Wait briefly for first JPEG so /video_feed can stream immediately.
        for _ in range(80):
            if camera_thread.get_latest_jpeg():
                break
            if not camera_thread.is_alive():
                err = getattr(camera_thread, "camera_error", None) or "Camera thread exited."
                camera_thread = None
                current_status = "idle"
                return jsonify({"ok": False, "error": err}), 500
            time.sleep(0.025)
    return jsonify({"ok": True, "status": "started", "current_status": current_status})


@app.route("/api/stop_camera", methods=["GET", "POST"])
def stop_camera():
    global current_status
    report_id = _finalize_camera_session()
    return jsonify(
        {
            "status": "stopped",
            "current_status": current_status,
            "report_id": report_id,
            "report_url": url_for("session_report", sid=report_id) if report_id else None,
        }
    )


@app.route("/api/state")
def api_state():
    if "logged_in" not in session:
        return jsonify({"error": "unauthorized"}), 401
    global current_status
    data = {
        "status": current_status,
        "prediction": "No sign detected",
        "confidence": 0.0,
        "building_phrase": "",
        "is_running": False,
        "camera_error": None,
        "camera_live": False,
    }
    if camera_thread and camera_thread.is_alive():
        data["is_running"] = True
        data["prediction"] = getattr(camera_thread, "display_prediction", data["prediction"])
        data["confidence"] = float(getattr(camera_thread, "display_confidence", 0.0))
        data["building_phrase"] = getattr(camera_thread, "display_building_phrase", "")
        data["camera_error"] = getattr(camera_thread, "camera_error", None)
        data["camera_live"] = bool(getattr(camera_thread, "_had_real_frame", False))
    return jsonify(data)


@app.route("/api/snapshot")
def api_snapshot():
    """Single JPEG frame — reliable preview for browsers where MJPEG <img> is flaky."""
    if "logged_in" not in session:
        return Response(status=401)
    wait_jpg = _waiting_jpeg_bytes()
    jpg = wait_jpg
    if camera_thread and camera_thread.is_alive():
        jpg = camera_thread.get_latest_jpeg() or wait_jpg
    return Response(
        jpg,
        mimetype="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.route("/video_feed")
def video_feed():
    if "logged_in" not in session:
        return Response("Unauthorized", status=401, mimetype="text/plain")

    boundary = b"--frame\r\n"
    wait_jpg = _waiting_jpeg_bytes()

    @stream_with_context
    def gen():
        while True:
            if camera_thread is None or not camera_thread.is_alive():
                # Keep the stream alive so the browser does not hang on first byte.
                yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + wait_jpg + b"\r\n"
                time.sleep(0.12)
                continue
            jpg = camera_thread.get_latest_jpeg() or wait_jpg
            yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1 / 30)

    return Response(
        gen(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/session_report/<sid>")
def session_report(sid: str):
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", sid or ""):
        return Response("Invalid session id", status=400)
    path = os.path.join(Config.BASE_DIR, "data", "sessions", f"{sid}.json")
    if not os.path.isfile(path):
        return Response("Report not found", status=404)
    return render_template("report.html", sid=sid)


@app.route("/api/session_report/<sid>")
def api_session_report(sid: str):
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", sid or ""):
        return jsonify({"error": "invalid id"}), 400
    path = os.path.join(Config.BASE_DIR, "data", "sessions", f"{sid}.json")
    if not os.path.isfile(path):
        return jsonify({"error": "not found"}), 404
    import json

    with open(path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


def _shutdown_camera():
    try:
        _finalize_camera_session()
    except Exception:
        pass


if __name__ == "__main__":
    import atexit

    atexit.register(_shutdown_camera)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
