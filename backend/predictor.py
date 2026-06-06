import joblib
import numpy as np
from collections import deque, Counter
import sqlite3
import os

from sklearn.ensemble import RandomForestClassifier

from utils.config import Config
from utils.sign_labels import SIGN_LABELS

# ---------------------------------------------------------------------------
# Module-level constants — adjust here without touching any class
# ---------------------------------------------------------------------------
# Only accept a smoothed prediction whose average confidence exceeds this.
CONFIDENCE_THRESHOLD: float = 0.40
# Toggle to True to print per-frame probabilities in the inference worker.
DEBUG_MODE: bool = True


# ---------------------------------------------------------------------------
# PredictionSmoother
# ---------------------------------------------------------------------------
class PredictionSmoother:
    """
    Sliding-window majority-vote smoother for real-time sign predictions.

    How it works
    ------------
    Every raw (label, confidence) pair from the model is pushed into a
    fixed-length deque.  A prediction is only declared "stable" when:
      1. The most-frequent label occupies >= `min_ratio` of the window, AND
      2. The average confidence for that label >= `conf_threshold`.

    Calling ``reset()`` immediately clears the window (use when the hand
    leaves the frame so stale history cannot influence the next sign).
    """

    def __init__(
        self,
        window_size: int = 15,
        min_ratio: float = 0.50,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.window_size = window_size
        self.min_ratio = min_ratio
        self.conf_threshold = conf_threshold
        self._window: deque[tuple[str, float]] = deque(maxlen=window_size)

    # ------------------------------------------------------------------
    def push(self, label: str, confidence: float) -> None:
        """Add one frame's (label, confidence) result to the window."""
        self._window.append((label, float(confidence)))

    # ------------------------------------------------------------------
    def get_stable_prediction(self) -> tuple[str | None, float]:
        """
        Return (label, avg_confidence) if a stable winner exists,
        or (None, 0.0) if the window is not yet decisive.
        """
        if not self._window:
            return None, 0.0

        counts: Counter[str] = Counter(lbl for lbl, _ in self._window)
        most_common_label, most_common_count = counts.most_common(1)[0]

        # Must dominate the window
        if most_common_count / len(self._window) < self.min_ratio:
            return None, 0.0

        # Average confidence for the dominant label only
        label_confs = [c for lbl, c in self._window if lbl == most_common_label]
        avg_conf = sum(label_confs) / len(label_confs)

        if avg_conf < self.conf_threshold:
            return None, 0.0

        return most_common_label, avg_conf

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear the window — call when the hand leaves the frame."""
        self._window.clear()

    def __len__(self) -> int:
        return len(self._window)


class Predictor:
    def __init__(self):
        self.model = None
        self.model_path = os.path.join(Config.BASE_DIR, "models", "sign_model.pkl")
        self.db_path = os.path.join(Config.BASE_DIR, "database", "users.db")
        self.load_model()
        self.ensure_intro_model()
        self.init_db()
    
    def init_db(self):
        """Initialize SQLite database with users"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        
        # Insert default user
        try:
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                         ('admin', 'admin123'))
        except sqlite3.IntegrityError:
            pass
        
        conn.commit()
        conn.close()
    
    def authenticate_user(self, username, password):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username=? AND password=?", 
                      (username, password))
        user = cursor.fetchone()
        conn.close()
        return user is not None
    
    def load_model(self):
        """Load trained model; missing or corrupt file leaves model unset."""
        if not os.path.exists(self.model_path):
            print(f"[predictor] Model not found: {self.model_path}")
            self.model = None
            return
        if os.path.getsize(self.model_path) == 0:
            print(f"[predictor] Model file is empty: {self.model_path}")
            self.model = None
            return
        try:
            self.model = joblib.load(self.model_path)
            print(f"[predictor] Model loaded: {self.model_path}")
        except Exception as e:
            print(f"[predictor] Model load error: {e}")
            self.model = None

    def ensure_intro_model(self) -> None:
        """Log a warning if no real model is loaded — no fake random model."""
        if self.model is not None:
            return
        print(
            "[predictor] WARNING: No trained model found at:",
            self.model_path,
            "\n  Run  python scripts/train_model.py  to train a real model."
        )

    @staticmethod
    def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize hand landmarks so the model is position- and scale-invariant.
        Each hand (63 values = 21 pts × 3) is independently centered on its
        wrist landmark and scaled by the max spread of that hand's points.
        This means the same sign looks identical regardless of where in the
        frame the hand is or how close the camera is.
        """
        lm = landmarks.copy().reshape(-1)  # flat (126,) or (63,)
        total = len(lm)
        out = np.zeros_like(lm)
        hand_size = 63  # 21 landmarks × 3 coords

        for hand_idx in range(total // hand_size):
            start = hand_idx * hand_size
            hand = lm[start : start + hand_size].reshape(21, 3)

            # skip padding hands (all zeros)
            if np.all(hand == 0):
                out[start : start + hand_size] = 0.0
                continue

            # center on wrist (landmark 0)
            wrist = hand[0].copy()
            hand = hand - wrist

            # scale by max distance from wrist
            dists = np.linalg.norm(hand, axis=1)
            max_d = dists.max()
            if max_d > 1e-6:
                hand = hand / max_d

            out[start : start + hand_size] = hand.reshape(-1)

        return out

    def predict(self, landmarks, debug: bool = False):
        """Make prediction - returns (label, confidence).

        Args:
            landmarks: Raw landmark array (126 or 63 floats).
            debug:     When True, print the top-5 class probabilities.
        """
        if self.model is None:
            return "MODEL NOT LOADED", 0.0

        try:
            normalized = self.normalize_landmarks(landmarks)
            feat = normalized.reshape(1, -1)
            prediction = self.model.predict(feat)[0]
            try:
                proba = self.model.predict_proba(feat)
                confidence = float(proba.max())
                if debug:
                    classes = self.model.classes_
                    top_n = min(5, len(classes))
                    top_idx = np.argsort(proba[0])[::-1][:top_n]
                    print("[DEBUG predictor] top predictions:")
                    for idx in top_idx:
                        print(f"  {classes[idx]}: {proba[0][idx]:.3f}")
            except Exception:
                confidence = 1.0
            return prediction, float(confidence)
        except Exception as e:
            print(f"Prediction error: {e}")
            return "ERROR", 0.0

    def predict_smoothed(
        self,
        landmarks: np.ndarray,
        smoother: "PredictionSmoother",
        debug: bool = False,
    ) -> tuple[str, float]:
        """
        Thin wrapper that runs ``predict()``, feeds the result into the
        supplied ``smoother``, and returns the smoother's stable decision.

        Returns
        -------
        (stable_label, confidence)
            stable_label is ``"Uncertain"`` when the window has not yet
            reached a decisive majority, or ``"MODEL NOT LOADED"`` /
            ``"ERROR"`` on hard failures.
        """
        raw_label, raw_conf = self.predict(landmarks, debug=debug)

        if raw_label in ("MODEL NOT LOADED", "ERROR"):
            smoother.reset()
            return raw_label, 0.0

        smoother.push(raw_label, raw_conf)
        stable_label, stable_conf = smoother.get_stable_prediction()

        if stable_label is None:
            return "Uncertain", 0.0

        return stable_label, stable_conf