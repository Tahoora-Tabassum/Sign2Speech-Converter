import time
from typing import Callable


class PhraseBuilder:
    WORD_GAP_SECONDS = 1.2    # was 1.5
    SENTENCE_GAP_SECONDS = 2.0  # was 3.0 

    def __init__(
        self,
        on_phrase: Callable[[str, float, list[str]], None],
    ):
        self._on_phrase = on_phrase
        self._current_word: list[str] = []
        self._sentence_buf: list[str] = []
        self._last_sign_time: float | None = None

    def reset(self) -> None:
        self._current_word.clear()
        self._sentence_buf.clear()
        self._last_sign_time = None

    def building_phrase(self) -> str:
        """Visual text buffer on screen showing both the sentence and the current spelling word."""
        sentence = " ".join(self._sentence_buf)
        current = "".join(self._current_word)
        if sentence and current:
            return f"{sentence} {current}"
        elif sentence:
            return sentence
        else:
            return current

    def tick(self, now: float) -> None:
        """Check for pause detection to flush words/sentences."""
        if self._last_sign_time is None:
            return
        
        elapsed = now - self._last_sign_time
        
        if elapsed > self.WORD_GAP_SECONDS and self._current_word:
            self._flush_word()
            
        if elapsed > self.SENTENCE_GAP_SECONDS and self._sentence_buf:
            self._flush_sentence(now)

    def push_confirmed(self, sign: str, t: float | None = None) -> None:
        now = time.time() if t is None else t
        
        if self._last_sign_time is not None:
            elapsed = now - self._last_sign_time
            if elapsed > self.SENTENCE_GAP_SECONDS:
                self._flush_sentence(now)
            elif elapsed > self.WORD_GAP_SECONDS:
                self._flush_word()
                
        sign = sign.lower()
        if len(sign) == 1:
            # It's a letter, append to current word
            self._current_word.append(sign)
        else:
            # It's a full word, flush any spelling in progress
            self._flush_word()
            # Avoid repetition of the exact same word
            if not self._sentence_buf or self._sentence_buf[-1] != sign:
                self._sentence_buf.append(sign)
                
        self._last_sign_time = now

    def force_flush(self, now: float | None = None) -> None:
        t = time.time() if now is None else now
        self._flush_word()
        self._flush_sentence(t)

    def _flush_word(self) -> None:
        if not self._current_word:
            return
        word = "".join(self._current_word)
        self._current_word.clear()
        if not self._sentence_buf or self._sentence_buf[-1] != word:
            self._sentence_buf.append(word)

    def _flush_sentence(self, now: float) -> None:
        self._flush_word()
        if not self._sentence_buf:
            self._last_sign_time = None
            return
            
        words = list(self._sentence_buf)
        text = " ".join(words)
        self._sentence_buf.clear()
        self._last_sign_time = None
        
        if text:
            self._on_phrase(text, now, words)
