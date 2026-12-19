"""One entry point for local setup checks, dashboard and passive monitoring."""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def doctor():
    required = ('numpy', 'pandas', 'sklearn', 'streamlit', 'scapy', 'tldextract')
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    for name in required:
        print(f"[{'MISSING' if name in missing else 'OK'}] {name}")
    print('[INFO] TensorFlow: ' + ('available' if importlib.util.find_spec('tensorflow') else 'absent; RF-only mode'))
    from classifiers import models_exist, lstm_exists
    print('[INFO] RF models: ' + ('present' if models_exist() else 'not trained'))
    print('[INFO] LSTM model: ' + ('present' if lstm_exists() else 'not trained'))
    print('[INFO] Seven-feature deployed models and 12-feature research models stay separate.')
    return int(bool(missing))


def main():
    parser = argparse.ArgumentParser(description='DNS Tunnel Observatory')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('doctor', help='Check dependencies and model readiness')
    dashboard = commands.add_parser('dashboard', help='Open local dashboard')
    dashboard.add_argument('--port', type=int, default=8501)
    monitor = commands.add_parser('monitor', help='Passively capture DNS and write dashboard events')
    monitor.add_argument('--interface', default=None)
    monitor.add_argument('--count', type=int, default=0)
    monitor.add_argument('--no-lstm', action='store_true')
    args = parser.parse_args()
    if args.command == 'doctor':
        return doctor()
    if args.command == 'dashboard':
        return subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(ROOT / 'dashboard.py'),
                                '--server.address=127.0.0.1', f'--server.port={args.port}',
                                '--browser.gatherUsageStats=false'], cwd=ROOT)
    from pipeline import DetectionPipeline
    from event_store import EventStore
    pipeline = DetectionPipeline(use_lstm=not args.no_lstm)
    store = EventStore()
    print('Passive DNS capture running. Ctrl+C stops capture. Windows needs Npcap and capture permission.')
    try:
        pipeline.process_live(interface=args.interface, packet_count=args.count, on_result=store.write)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
