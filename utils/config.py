import os

# Project root (directory that contains app.py, backend/, frontend/, etc.)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class Config:
    BASE_DIR = BASE_DIR
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-key-change-for-production")
    # Webcam: set BLACKBOX_CAMERA_INDEX=0/1/2 if auto-detect fails. Optional BLACKBOX_CAMERA_API=MSMF|DSHOW
    CAMERA_INDEX = _env_int("BLACKBOX_CAMERA_INDEX", -1)
    CAMERA_API = os.environ.get("BLACKBOX_CAMERA_API", "").strip().upper()
