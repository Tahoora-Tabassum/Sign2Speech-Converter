import os
import time
import traceback
from threading import Lock, Thread

import cv2
import mediapipe as mp
import numpy as np

from backend.inference_worker import InferenceWorker
from backend.phrase_builder import PhraseBuilder
from backend.predictor import PredictionSmoother
from utils.config import Config
from utils.sign_labels import SIGN_LABELS


# Change these constants at the top of camera.py:
CONFIDENCE_ACCEPT = 0.45
HOLD_SECONDS = 0.6
SPEAK_SAME_SIGN_COOLDOWN = 2.0
_JITTER_THRESHOLD: float = 0.035

# ---------------------------------------------------------------------------
# Debug / tuning flags  (toggle here — no log spam by default)
# ---------------------------------------------------------------------------
# Set DEBUG_MODE = True to print per-frame probabilities and hand-loss events.
DEBUG_MODE: bool = False
# Landmark L2-norm change below this is treated as jitter — skip inference.
_JITTER_THRESHOLD: float = 0.02

COL_DIM = (40, 80, 180)  # BGR
COL_MID = (80, 160, 255)
COL_CORE = (180, 220, 255)


def _encode_jpeg_bgr(frame: np.ndarray, quality: int = 82) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def _message_frame(lines: list[str]) -> bytes:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    y = 40
    for line in lines[:8]:
        cv2.putText(
            img,
            line[:70],
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 200, 255),
            2,
            cv2.LINE_AA,
        )
        y += 36
    out = _encode_jpeg_bgr(img, 75)
    return out if out else b""


def _api_from_name(name: str) -> int | None:
    if not name:
        return None
    return getattr(cv2, f"CAP_{name}", None)


def _open_capture():
    """Try common backends / indices so Windows laptops actually open a device."""
    preferred_idx = Config.CAMERA_INDEX
    forced_api = _api_from_name(Config.CAMERA_API) if Config.CAMERA_API else None

    api_order: list[int | None] = []

    def _add_api(a: int | None) -> None:
        if a not in api_order:
            api_order.append(a)

    if forced_api is not None:
        _add_api(forced_api)
    if os.name == "nt":
        for nm in ("CAP_MSMF", "CAP_DSHOW"):
            a = getattr(cv2, nm, None)
            _add_api(a)
    _add_api(getattr(cv2, "CAP_ANY", None))
    _add_api(None)

    if preferred_idx >= 0:
        indices = [preferred_idx, 0, 1, 2]
    else:
        indices = [0, 1, 2]

    seen: set[tuple[int, int | None]] = set()
    for idx in indices:
        for api in api_order:
            key = (idx, api)
            if key in seen:
                continue
            seen.add(key)
            try:
                cap = cv2.VideoCapture(idx, api) if api is not None else cv2.VideoCapture(idx)
            except Exception:
                continue
            if cap is None:
                continue
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                ok = False
                frm = None
                for _ in range(25):
                    ok, frm = cap.read()
                    if ok and frm is not None:
                        break
                    time.sleep(0.03)
                if ok and frm is not None:
                    return cap, None
                try:
                    cap.release()
                except Exception:
                    pass
            else:
                try:
                    cap.release()
                except Exception:
                    pass

    hint = "Set env BLACKBOX_CAMERA_INDEX=0|1|2 and/or BLACKBOX_CAMERA_API=MSMF|DSHOW."
    return None, f"Could not open any webcam. {hint}"


def _landmarks_to_pixels(hand_landmarks, w: int, h: int) -> list[tuple[int, int]]:
    pts = []
    for lm in hand_landmarks.landmark:
        pts.append((int(lm.x * w), int(lm.y * h)))
    return pts


def _draw_neon_skeleton(frame, pts, connections) -> None:
    for i, j in connections:
        p1, p2 = pts[i], pts[j]
        cv2.line(frame, p1, p2, COL_DIM, 7, lineType=cv2.LINE_AA)
        cv2.line(frame, p1, p2, COL_MID, 4, lineType=cv2.LINE_AA)
        cv2.line(frame, p1, p2, COL_CORE, 2, lineType=cv2.LINE_AA)


def _is_hand_stable(
    current: np.ndarray,
    previous: np.ndarray | None,
    threshold: float = _JITTER_THRESHOLD,
) -> bool:
    """
    Returns True when the hand has barely moved between frames (jitter / noise).
    In that case the caller should skip re-submitting to the inference worker
    to avoid redundant sklearn calls on effectively identical input.
    """
    if previous is None:
        return False
    return float(np.linalg.norm(current - previous)) < threshold


def _apply_blur_background_sharp_hands(
    out_frame: np.ndarray, original: np.ndarray, multi_hand_landmarks, connections
) -> None:
    h, w = original.shape[:2]
    all_pts = []
    for hand_landmarks in multi_hand_landmarks:
        all_pts.extend([[int(lm.x * w), int(lm.y * h)] for lm in hand_landmarks.landmark])
    
    pts = np.array(all_pts, dtype=np.int32)
    hull = cv2.convexHull(pts)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.dilate(mask, np.ones((31, 31), np.uint8), iterations=1)

    blurred = cv2.GaussianBlur(original, (51, 51), 0)
    out_frame[:] = blurred
    sharp_region = mask > 0
    out_frame[sharp_region] = original[sharp_region]

    for hand_landmarks in multi_hand_landmarks:
        pix = _landmarks_to_pixels(hand_landmarks, w, h)
        _draw_neon_skeleton(out_frame, pix, connections)


def _draw_glow_text(frame, text, org, font_scale=1.0):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, org, font, font_scale, (120, 60, 20), 6, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, font_scale, (255, 120, 40), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, font_scale, (255, 230, 180), 2, cv2.LINE_AA)


class CameraThread(Thread):
    def __init__(self, predictor, speech_engine, sign_session):
        super().__init__(daemon=True)
        self.predictor = predictor
        self.speech_engine = speech_engine
        self.sign_session = sign_session

        self.running = False
        self._frame_idx = 0

        self._infer_lock = Lock()
        self._pending_landmarks: np.ndarray | None = None

        self._result_lock = Lock()
        self._last_pred = "No sign detected"
        self._last_conf = 0.0

        self._jpeg_lock = Lock()
        self._latest_jpeg: bytes | None = None

        self.display_prediction = "No sign detected"
        self.display_confidence = 0.0
        self.display_building_phrase = ""

        self.camera_error: str | None = None
        self._had_real_frame = False

        self._candidate_label: str | None = None
        self._candidate_since: float | None = None

        self._last_confirmed_word: str | None = None
        self._last_confirmed_time = 0.0

        self._last_spoken_phrase: str | None = None
        self._last_spoken_phrase_time = 0.0

        # --- Stability enhancements ---
        # Sliding-window smoother: majority-vote + avg-confidence gate.
        self._smoother = PredictionSmoother(window_size=15, min_ratio=0.50)
        # Track previous landmark array to skip jitter re-submissions.
        self._last_lm_arr: np.ndarray | None = None

        self._phrase_builder = PhraseBuilder(on_phrase=self._on_phrase_complete)

        self.mp_hands = mp.solutions.hands
        self.hands = None  # created in run() after VideoCapture opens (heavy init)

        self._inference_worker: InferenceWorker | None = None

    def _publish_jpeg_bytes(self, blob: bytes | None) -> None:
        if not blob:
            return
        with self._jpeg_lock:
            self._latest_jpeg = blob

    def _should_run(self) -> bool:
        return self.running

    def _get_pending_landmarks(self) -> np.ndarray | None:
        with self._infer_lock:
            if self._pending_landmarks is None:
                return None
            data = self._pending_landmarks
            self._pending_landmarks = None
            return data

    def _set_inference_result(self, pred: str, conf: float) -> None:
        with self._result_lock:
            self._last_pred = pred
            self._last_conf = conf

    def _read_inference_result(self) -> tuple[str, float]:
        with self._result_lock:
            return self._last_pred, self._last_conf

    def _submit_landmarks(self, landmarks_63: np.ndarray) -> None:
        with self._infer_lock:
            self._pending_landmarks = landmarks_63.astype(np.float32).copy()

    def _on_phrase_complete(self, text: str, ts: float, words: list[str]) -> None:
        self.sign_session.add_phrase(text, ts, words)
        if (
            self._last_spoken_phrase == text
            and (ts - self._last_spoken_phrase_time) < SPEAK_SAME_SIGN_COOLDOWN
        ):
            return
        self._last_spoken_phrase = text
        self._last_spoken_phrase_time = ts
        self.speech_engine.speak(text)

    def _try_confirm_sign(self, label: str, conf: float, now: float) -> None:
        if label in ("MODEL NOT LOADED", "ERROR", "NO SIGN DETECTED", ""):
            self._candidate_label = None
            self._candidate_since = None
            return

        if self._candidate_label != label:
            self._candidate_label = label
            self._candidate_since = now
            return

        if self._candidate_since is None:
            self._candidate_since = now
            return

        if now - self._candidate_since < HOLD_SECONDS:
            return

        if (
            self._last_confirmed_word == label
            and (now - self._last_confirmed_time) < SPEAK_SAME_SIGN_COOLDOWN
        ):
            self._candidate_label = None
            self._candidate_since = None
            return

        self._last_confirmed_word = label
        self._last_confirmed_time = now
        self._candidate_label = None
        self._candidate_since = None

        self.sign_session.add_confirmed_sign(label, conf, now)
        self._phrase_builder.push_confirmed(label, now)
        
        # Removed instant speech

    def get_latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    def run(self) -> None:
        self.running = True
        self.camera_error = None
        self._had_real_frame = False
        cap = None

        try:
            self._publish_jpeg_bytes(
                _message_frame(
                    [
                        "STARTING_PIPELINE",
                        "Opening webcam (this can take a few seconds)...",
                    ]
                )
            )

            cap, err = _open_capture()
            if cap is None:
                self.camera_error = err or "Camera open failed"
                while self.running:
                    self._publish_jpeg_bytes(
                        _message_frame(
                            [
                                "CAMERA OFFLINE",
                                self.camera_error,
                                "Allow camera in Windows privacy settings,",
                                "close other apps using the webcam,",
                                "Set BLACKBOX_CAMERA_INDEX / BLACKBOX_CAMERA_API,",
                                "then press STOP then START.",
                            ]
                        )
                    )
                    time.sleep(0.2)
                return

            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.6,
            )

            self._inference_worker = InferenceWorker(
                self.predictor,
                self._should_run,
                self._get_pending_landmarks,
                self._set_inference_result,
            )
            self._inference_worker.start()

            fail_reads = 0
            while self.running:
                try:
                    ret, frame = cap.read()
                except Exception as e:
                    self.camera_error = f"read error: {e}"
                    self._publish_jpeg_bytes(_message_frame(["CAMERA READ ERROR", str(e)]))
                    time.sleep(0.2)
                    continue

                if not ret or frame is None:
                    fail_reads += 1
                    if fail_reads > 60:
                        self.camera_error = "Camera stopped sending frames."
                        self._publish_jpeg_bytes(
                            _message_frame([self.camera_error, "Try replugging the webcam."])
                        )
                    time.sleep(0.02)
                    continue

                fail_reads = 0
                self._had_real_frame = True
                self.camera_error = None

                frame = cv2.flip(frame, 1)
                original = frame.copy()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                try:
                    results = self.hands.process(frame_rgb)
                except Exception as e:
                    self._publish_jpeg_bytes(_message_frame(["HAND TRACKER ERROR", str(e)]))
                    time.sleep(0.05)
                    continue

                now = time.time()
                self._phrase_builder.tick(now)

                prediction = "No sign detected"
                confidence = 0.0

                if results.multi_hand_landmarks:
                    h, w = frame.shape[:2]
                    landmarks = []
                    for hand_landmarks in results.multi_hand_landmarks[:2]:
                        for lm in hand_landmarks.landmark:
                            landmarks.extend([lm.x, lm.y, lm.z])
                            
                    if len(results.multi_hand_landmarks) == 1:
                        landmarks.extend([0.0] * 63)
                        
                    lm_arr = np.array(landmarks, dtype=np.float32)

                    self._frame_idx += 1
                    # --- Input Stabilization: skip inference if hand is jittering ---
                    if self._frame_idx % 2 == 0:
                        if not _is_hand_stable(lm_arr, self._last_lm_arr):
                            self._submit_landmarks(lm_arr)
                        self._last_lm_arr = lm_arr.copy()

                    raw_pred, raw_conf = self._read_inference_result()

                    # --- Stage 1: low confidence gate (feeds raw results into smoother) ---
                    prediction = "No sign detected"
                    confidence = 0.0
                    if raw_conf >= CONFIDENCE_ACCEPT:
                        label = str(raw_pred).strip().upper()
                        if label in SIGN_LABELS:
                            self._smoother.push(label, raw_conf)
                            if DEBUG_MODE:
                                print(
                                    f"[DEBUG camera] raw={label} "
                                    f"conf={raw_conf:.3f} "
                                    f"window={len(self._smoother)}/{self._smoother.window_size}"
                                )
                        else:
                            if DEBUG_MODE:
                                print(f"[DEBUG camera] unknown label '{label}' ignored")
                    else:
                        if DEBUG_MODE:
                            print(f"[DEBUG camera] low conf={raw_conf:.3f} — not fed to smoother")

                    # --- Stage 2: smoother gate (majority-vote + avg-confidence threshold) ---
                    stable_label, stable_conf = self._smoother.get_stable_prediction()
                    if stable_label is not None and stable_label in SIGN_LABELS:
                        prediction = stable_label
                        confidence = stable_conf
                        self._try_confirm_sign(prediction, stable_conf, now)
                    else:
                        self._candidate_label = None
                        self._candidate_since = None

                    _apply_blur_background_sharp_hands(
                        frame, original, results.multi_hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                else:
                    # No hand in frame — reset smoother and jitter baseline
                    self._candidate_label = None
                    self._candidate_since = None
                    self._smoother.reset()
                    self._last_lm_arr = None
                    if DEBUG_MODE:
                        print("[DEBUG camera] No hand detected — smoother reset")
                    blurred = cv2.GaussianBlur(original, (51, 51), 0)
                    frame[:] = blurred
                    prediction = "No sign detected"
                    confidence = 0.0

                self.display_prediction = prediction
                self.display_confidence = confidence
                self.display_building_phrase = self._phrase_builder.building_phrase()

                phrase = self.display_building_phrase
                if phrase:
                    _draw_glow_text(frame, phrase[:80], (16, frame.shape[0] - 28), font_scale=0.9)

                blob = _encode_jpeg_bgr(frame, 82)
                if blob:
                    self._publish_jpeg_bytes(blob)

        except Exception as e:
            self.camera_error = f"{type(e).__name__}: {e}"
            print("[camera] crashed:", traceback.format_exc())
            self._publish_jpeg_bytes(_message_frame(["CAMERA THREAD CRASHED", self.camera_error]))
        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            self._phrase_builder.force_flush()
            if self._inference_worker is not None:
                self._inference_worker.join(timeout=2.0)
            try:
                if self.hands is not None:
                    self.hands.close()
            except Exception:
                pass

    def stop(self) -> None:
        self.running = False
