"""Bounded rotating JSON event stream shared by capture and dashboard."""
import json
import logging
from dataclasses import asdict
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class EventStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else ROOT / 'logs' / 'events.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger('dns.events.' + str(self.path.resolve()))
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        if not self.logger.handlers:
            handler = RotatingFileHandler(self.path, maxBytes=5_000_000, backupCount=3, encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(handler)

    def write(self, result):
        self.logger.info(json.dumps(asdict(result), allow_nan=False))


def recent_events(path=None, limit=500):
    path = Path(path) if path else ROOT / 'logs' / 'events.jsonl'
    if not path.exists():
        return []
    # Read a bounded tail even after a long capture session.
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 2_000_000))
        if size > 2_000_000:
            stream.readline()
        lines = stream.read().splitlines()[-limit:]
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except (ValueError, UnicodeError):
            continue  # A concurrently written final line will arrive at the next refresh.
    return events
