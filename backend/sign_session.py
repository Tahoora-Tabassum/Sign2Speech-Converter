import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from utils.config import Config


@dataclass
class SignSession:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    total_signs: int = 0
    total_phrases: int = 0
    confidence_sum: float = 0.0
    confidence_samples: int = 0
    phrases: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_confirmed_sign(self, word: str, confidence: float, ts: float) -> None:
        with self._lock:
            self.total_signs += 1
            self.confidence_sum += float(confidence)
            self.confidence_samples += 1

    def add_phrase(self, text: str, ts: float, words: list[str]) -> None:
        with self._lock:
            self.total_phrases += 1
            self.phrases.append(
                {"text": text, "timestamp": ts, "words": list(words)}
            )

    def finalize(self) -> dict[str, Any]:
        with self._lock:
            self.ended_at = time.time()
            duration = self.ended_at - self.started_at
            avg_conf = (
                self.confidence_sum / self.confidence_samples
                if self.confidence_samples
                else 0.0
            )
            return {
                "id": self.id,
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "duration_seconds": round(duration, 2),
                "total_signs_detected": self.total_signs,
                "total_phrases_generated": self.total_phrases,
                "average_confidence": round(avg_conf, 4),
                "phrases": list(self.phrases),
            }

    def to_public_dict(self) -> dict[str, Any]:
        with self._lock:
            duration = (
                (self.ended_at or time.time()) - self.started_at
                if self.started_at
                else 0.0
            )
            avg_conf = (
                self.confidence_sum / self.confidence_samples
                if self.confidence_samples
                else 0.0
            )
            return {
                "id": self.id,
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "duration_seconds": round(duration, 2),
                "total_signs_detected": self.total_signs,
                "total_phrases_generated": self.total_phrases,
                "average_confidence": round(avg_conf, 4),
                "phrases": list(self.phrases),
            }


def save_session_json(payload: dict[str, Any]) -> str:
    root = os.path.join(Config.BASE_DIR, "data", "sessions")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f"{payload['id']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
