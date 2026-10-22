"""Allow providers to finish cancellation and save partial results."""

import signal
from contextlib import contextmanager


@contextmanager
def stop_on_signals(stop):
    """Keep repeated Ctrl+C from interrupting cancellation and the final download."""

    def request_stop(signum, frame):
        if not stop.is_set():
            print("\nStopping GPU jobs; saving partial results...", flush=True)
        stop.set()

    previous = {
        number: signal.signal(number, request_stop)
        for number in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
