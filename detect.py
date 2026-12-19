"""
DNS Tunneling Detector — Command-Line Interface
Usage examples:
    python detect.py --domain "abc123def456.evil.com"
    python detect.py --csv queries.csv --output results.csv
    python detect.py --pcap capture.pcap --output results.csv
    python detect.py --live --interface eth0
    python detect.py --csv queries.csv --threshold 0.65 --no-lstm
"""

import argparse
import logging
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

LABEL_COLORS = {
    "HIGH RISK":   "\033[91m",  # red
    "MEDIUM RISK": "\033[93m",  # yellow
    "LOW RISK":    "\033[92m",  # green
    "BENIGN":      "\033[94m",  # blue
}
RESET = "\033[0m"


def _colorize(label: str) -> str:
    color = LABEL_COLORS.get(label, "")
    return f"{color}{label}{RESET}"


def print_result(r, verbose: bool = False):
    ts = time.strftime("%H:%M:%S", time.localtime(r.timestamp))
    label_str = _colorize(r.label)
    print(f"[{ts}] {label_str:30s} {r.domain}")
    if verbose and not r.whitelisted:
        print(f"         RF={r.p_rf:.4f}  LSTM={r.p_lstm:.4f}  "
              f"Fused={r.fused_score:.4f}  Rules={r.rule_score}/7")
        if r.rule_reasons:
            print(f"         Triggered: {'; '.join(r.rule_reasons)}")


def main():
    parser = argparse.ArgumentParser(
        description="DNS Tunneling Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Input modes
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain", "-d", type=str, help="Single domain to analyse")
    group.add_argument("--csv", type=str, help="CSV file with 'domain' column")
    group.add_argument("--pcap", type=str, help="PCAP file to analyse")
    group.add_argument("--live", action="store_true", help="Live capture mode")

    # Options
    parser.add_argument("--src-ip", default="0.0.0.0", help="Source IP (for --domain)")
    parser.add_argument("--response-len", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="Fusion decision threshold (default: 0.75)")
    parser.add_argument("--no-lstm", action="store_true",
                        help="Disable LSTM (Random Forest only)")
    parser.add_argument("--interface", "-i", type=str, default=None,
                        help="Network interface for live capture")
    parser.add_argument("--count", type=int, default=0,
                        help="Packet count for live capture (0=unlimited)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output CSV path for batch results")
    parser.add_argument("--output-json", type=str, default=None,
                        help="Output JSON path for batch results")
    parser.add_argument("--whitelist", type=str, default=None,
                        help="Custom whitelist file (one domain per line)")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--only-risks", action="store_true",
                        help="Only print HIGH/MEDIUM RISK queries")

    args = parser.parse_args()

    # Load pipeline
    from pipeline import DetectionPipeline, DNSRecord
    from classifiers import models_exist

    if not models_exist():
        logger.error("No trained models found. Run: python train.py")
        sys.exit(1)

    logger.info("Loading detection pipeline…")
    pipeline = DetectionPipeline(
        whitelist_file=args.whitelist,
        fusion_threshold=args.threshold,
        use_lstm=not args.no_lstm,
    )

    # ── Single domain ─────────────────────────────────────────
    if args.domain:
        record = DNSRecord(
            domain=args.domain,
            src_ip=args.src_ip,
            response_len=args.response_len,
        )
        result = pipeline.process_query(record)
        from event_store import EventStore
        EventStore().write(result)
        print_result(result, verbose=True)
        print(f"Inference mode: {result.inference_mode}")

        # Full JSON output
        if args.verbose:
            print("\nFull result:")
            print(json.dumps({
                "domain": result.domain,
                "label": result.label,
                "fused_score": result.fused_score,
                "p_rf": result.p_rf,
                "p_lstm": result.p_lstm,
                "rule_score": result.rule_score,
                "inference_mode": result.inference_mode,
                "rule_reasons": result.rule_reasons,
                "features": result.features,
                "processing_ms": result.processing_ms,
            }, indent=2))
        return

    # ── CSV ───────────────────────────────────────────────────
    if args.csv:
        if not os.path.isfile(args.csv):
            logger.error("File not found: %s", args.csv)
            sys.exit(1)

        results = pipeline.process_csv(args.csv)
        pipeline.print_summary(results)

        for r in results:
            if args.only_risks and r.label in ("BENIGN", "LOW RISK"):
                continue
            print_result(r, args.verbose)

        _save_output(pipeline, results, args)
        return

    # ── PCAP ─────────────────────────────────────────────────
    if args.pcap:
        if not os.path.isfile(args.pcap):
            logger.error("File not found: %s", args.pcap)
            sys.exit(1)

        results = pipeline.process_pcap(args.pcap)
        pipeline.print_summary(results)

        for r in results:
            if args.only_risks and r.label in ("BENIGN", "LOW RISK"):
                continue
            print_result(r, args.verbose)

        _save_output(pipeline, results, args)
        return

    # ── Live ─────────────────────────────────────────────────
    if args.live:
        logger.info("Live capture mode. Press Ctrl+C to stop.")
        try:
            pipeline.process_live(interface=args.interface, packet_count=args.count)
        except KeyboardInterrupt:
            logger.info("Stopped.")
        return


def _save_output(pipeline, results, args):
    from event_store import EventStore
    store = EventStore()
    for result in results:
        store.write(result)
    if args.output:
        df = pipeline.results_to_dataframe(results)
        df.to_csv(args.output, index=False)
        logger.info("Results saved to %s", args.output)

    if args.output_json:
        df = pipeline.results_to_dataframe(results)
        df.to_json(args.output_json, orient="records", indent=2)
        logger.info("Results saved to %s", args.output_json)


if __name__ == "__main__":
    main()
