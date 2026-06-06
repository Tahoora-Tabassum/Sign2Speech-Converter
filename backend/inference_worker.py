import threading
import time


class InferenceWorker(threading.Thread):
    """Runs model.predict off the main capture loop so capture never blocks on sklearn."""

    def __init__(self, predictor, should_run, get_pending, set_result, debug: bool = False):
        """
        Args:
            predictor:   Predictor instance.
            should_run:  Callable → bool; worker exits when it returns False.
            get_pending: Callable → np.ndarray | None; returns next landmark batch.
            set_result:  Callable(pred, conf) → None; stores inference result.
            debug:       When True, predictor.predict() will print top-5 probabilities
                         for every frame processed by this worker thread.
        """
        super().__init__(daemon=True, name="inference-worker")
        self.predictor = predictor
        self._should_run = should_run
        self._get_pending = get_pending
        self._set_result = set_result
        self._debug = debug

    def run(self) -> None:
        while self._should_run():
            sample = self._get_pending()
            if sample is None:
                time.sleep(0.002)
                continue
            pred, conf = self.predictor.predict(sample, debug=self._debug)
            self._set_result(pred, float(conf))

