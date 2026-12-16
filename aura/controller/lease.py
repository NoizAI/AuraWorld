"""Renew the job lease during execution without changing job or call status.

If the worker stops renewing, the controller can detect the expired lease.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager


class Heartbeat:
    """Renews the job lease while a long action runs (a dead worker's lease lapses)."""

    def __init__(self, controller, job):
        self.controller, self.job, self.event = controller, job, threading.Event()
        self.thread = threading.Thread(target=self._loop, name=f"lease-heartbeat:{job['id']}", daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.event.wait(self.controller.limits["heartbeat_seconds"]):
            try:
                self.controller.heartbeat(self.job["id"], self.job["token"])
            except Exception:  # noqa: BLE001 - a fenced-out or finished job stops renewing
                return

    def stop(self):
        self.event.set()


@contextmanager
def renewing(controller, job):
    """Renew `job`'s lease for the duration of the block; stop on success, failure or exception."""
    beat = Heartbeat(controller, job)
    try:
        yield beat
    finally:
        beat.stop()
