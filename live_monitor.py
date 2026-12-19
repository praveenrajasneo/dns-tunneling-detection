"""Own a single passive capture for the lifetime of the dashboard process."""
from threading import Event, Lock, Thread

from event_store import EventStore
from pipeline import DetectionPipeline


def capture_interfaces():
    from scapy.all import conf

    return {adapter.network_name: adapter.name for adapter in conf.ifaces.values() if adapter.ip}


class LiveMonitor:
    def __init__(self):
        self._lock = Lock()
        self._thread = None
        self._stop = Event()
        self._state = 'Stopped'
        self._error = None

    def status(self):
        with self._lock:
            return self._state, self._error

    def start(self, interface, threshold, use_lstm):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._state, self._error = 'Starting', None
            self._thread = Thread(target=self._capture, args=(interface, threshold, use_lstm), daemon=True)
            self._thread.start()

    def stop(self):
        with self._lock:
            if self._state in ('Starting', 'Monitoring'):
                self._state = 'Stopping'
                self._stop.set()

    def _capture(self, interface, threshold, use_lstm):
        def on_started():
            with self._lock:
                if not self._stop.is_set():
                    self._state = 'Monitoring'

        try:
            detector = DetectionPipeline(fusion_threshold=threshold, use_lstm=use_lstm)
            store = EventStore()
            detector.process_live(interface=interface, local_only=True, stop_event=self._stop,
                                  on_started=on_started,
                                  on_result=lambda result: store.write(result, origin='live'))
        except Exception as exc:
            with self._lock:
                self._state, self._error = 'Capture unavailable', str(exc)
        else:
            with self._lock:
                self._state = 'Stopped'
