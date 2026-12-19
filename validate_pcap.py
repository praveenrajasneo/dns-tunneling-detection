"""Replay a local PCAP through the detector and summarize observed results."""

import argparse
from collections import Counter
import csv
import json
from itertools import islice
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from packet_input import records_from_pcap
from pipeline import DetectionPipeline


def load_labels(path):
    """Read independently verified labels indexed in DNS query order."""
    labels = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not {'query_index', 'domain', 'label'}.issubset(reader.fieldnames or []):
            raise ValueError('Labels require query_index, domain and label columns.')
        for line, row in enumerate(reader, start=2):
            index = row['query_index'] or ''
            domain = (row['domain'] or '').strip().rstrip('.').lower()
            label = row['label']
            if not index.isascii() or not index.isdecimal() or not domain or label not in ('0', '1'):
                raise ValueError(f'Invalid query index, domain or binary label on CSV line {line}.')
            index = int(index)
            if index in labels:
                raise ValueError(f'Duplicate label for query index {index}.')
            cohort = (row.get('cohort') or '').strip().lower()
            if cohort == 'cdn' and label != '0':
                raise ValueError(f'The CDN false-positive cohort must be benign (CSV line {line}).')
            labels[index] = (domain, int(label), cohort)
    if not labels:
        raise ValueError('Labels CSV is empty.')
    return labels


def false_positive_summary(count, positives):
    rate = positives / count
    # Wilson interval treats queries as independent. Correlated DNS samples
    # can make this interval narrower than a capture-level interval.
    z = 1.959963984540054
    denominator = 1 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denominator
    radius = z * sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / denominator
    return {'queries': count, 'false_positives': positives, 'fpr_pct': 100 * rate,
            'wilson_95_pct_query_level': [100 * max(center - radius, 0), 100 * min(center + radius, 1)]}


def validate_capture(path, pipeline, labels=None, query_limit=None):
    latency = []
    latency_by_mode = {}
    modes = Counter()
    verdicts = Counter()
    counts = Counter()
    cdn = Counter()
    unpaired = 0
    start = perf_counter()
    records = records_from_pcap(str(path))
    for index, record in enumerate(islice(records, query_limit)):
        result = pipeline.process_query(record)
        latency.append(result.processing_ms)
        latency_by_mode.setdefault(result.inference_mode, []).append(result.processing_ms)
        modes[result.inference_mode] += 1
        verdicts[result.label] += 1
        unpaired += record.response_len == 0
        if labels is not None and index in labels:
            domain, expected, cohort = labels[index]
            if record.domain.rstrip('.').lower() != domain:
                raise ValueError(f'Label domain does not match capture at query index {index}.')
            predicted = int(result.label == 'HIGH RISK')
            counts[expected, predicted] += 1
            if cohort == 'cdn':
                cdn[predicted] += 1
    elapsed = perf_counter() - start
    if not latency:
        raise ValueError('The capture contains no supported DNS queries.')
    summary = {
        'queries': len(latency),
        'unpaired_queries': unpaired,
        'verdicts': dict(verdicts),
        'inference_modes': dict(modes),
        'scoring_ms': dict(zip(('median', 'p95', 'max'),
                               np.percentile(latency, [50, 95, 100]).tolist())),
        'scoring_p95_ms_by_mode': {mode: float(np.percentile(samples, 95))
                                   for mode, samples in latency_by_mode.items()},
        'offline_replay_seconds': round(elapsed, 4),
        'classification': None,
        'benign_cdn': None,
    }
    if labels is not None:
        if max(labels) >= len(latency):
            raise ValueError('A label query index is beyond the end of the capture.')
        tn, fp, fn, tp = (counts[0, 0], counts[0, 1], counts[1, 0], counts[1, 1])
        summary['classification'] = {
            'positive_verdict': 'HIGH RISK',
            'labeled_queries': len(labels),
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'accuracy_pct': 100 * (tn + tp) / len(labels),
            'fpr_pct': 100 * fp / (tn + fp) if tn + fp else None,
            'recall_pct': 100 * tp / (fn + tp) if fn + tp else None,
        }
    if cdn:
        summary['benign_cdn'] = false_positive_summary(cdn.total(), cdn[1])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pcap', type=Path, required=True)
    parser.add_argument('--labels', type=Path, help='Optional query_index,domain,label CSV')
    parser.add_argument('--whitelist', type=Path, help='Additional CDN whitelist file')
    parser.add_argument('--no-lstm', action='store_true')
    parser.add_argument('--limit-queries', type=int, help='Process a chronological prefix of the capture')
    parser.add_argument('--compare-whitelist', action='store_true',
                        help='Replay twice with fresh state to measure the effect of CDN bypass')
    parser.add_argument('--output', type=Path, help='Write JSON summary to a new file')
    args = parser.parse_args()
    if args.limit_queries is not None and args.limit_queries <= 0:
        parser.error('--limit-queries must be positive')
    try:
        labels = load_labels(args.labels) if args.labels else None
        pipeline = DetectionPipeline(whitelist_file=args.whitelist, use_lstm=not args.no_lstm)
        summary = validate_capture(args.pcap, pipeline, labels, args.limit_queries)
        if args.compare_whitelist:
            unfiltered = DetectionPipeline(use_lstm=not args.no_lstm, use_whitelist=False)
            summary = {'whitelist_enabled': summary,
                       'whitelist_disabled': validate_capture(args.pcap, unfiltered, labels, args.limit_queries)}
        report = json.dumps(summary, indent=2)
        if args.output:
            with args.output.open('x', encoding='utf-8') as stream:
                stream.write(report + '\n')
        print(report)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
