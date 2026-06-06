import queue
import threading

import pyttsx3


class SpeechEngine:
    """
    Dedicated daemon worker consumes a queue so TTS never blocks the camera
    or inference threads. Lazy engine init on first utterance.
    """

    def __init__(self):
        self._q: queue.Queue[str | None] = queue.Queue()
        self._engine = None
        self._engine_lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True, name="tts-worker")
        self._worker.start()

    def _ensure_engine(self):
        with self._engine_lock:
            if self._engine is not None:
                return True
            try:
                eng = pyttsx3.init()
                eng.setProperty("rate", 150)
                eng.setProperty("volume", 1.0)
                
                voices = eng.getProperty('voices')
                for voice in voices:
                    if "Zira" in voice.name or "female" in voice.name.lower():
                        eng.setProperty('voice', voice.id)
                        break
                        
                self._engine = eng
                return True
            except Exception as e:
                print(f"[speech] TTS unavailable: {e}")
                return False

    def _run(self):
        while True:
            text = self._q.get()
            if text is None:
                break
            if not self._ensure_engine():
                continue
            try:
                with self._engine_lock:
                    eng = self._engine
                if eng is None:
                    continue
                eng.say(text)
                eng.runAndWait()
            except Exception as e:
                print(f"[speech] error: {e}")

    def speak(self, text: str) -> None:
        if not text:
            return
        self._q.put(text)

    def shutdown(self) -> None:
        self._q.put(None)
