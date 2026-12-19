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

    def write(self, result, *, origin=None):
        event = asdict(result)
        if origin is not None:
            event['origin'] = origin
        self.logger.info(json.dumps(event, allow_nan=False))


def recent_events(path=None, limit=500, *, origin=None):
    path = Path(path) if path else ROOT / 'logs' / 'events.jsonl'
    if not path.exists():
        return []
    # Read a bounded tail even after a long capture session.
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 2_000_000))
        if size > 2_000_000:
            stream.readline()
        lines = stream.read().splitlines()
    events = []
    for line in reversed(lines):
        if len(events) >= limit:
            break
        try:
            event = json.loads(line)
            if origin is None or event.get('origin') == origin:
                events.append(event)
        except (ValueError, UnicodeError):
            continue  # A concurrently written final line will arrive at the next refresh.
    return list(reversed(events))
