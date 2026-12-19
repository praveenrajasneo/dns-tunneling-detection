"""Measure the deployed detector during a bounded, passive DNS capture."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter, process_time, time

import numpy as np

from packet_input import capture_records
from pipeline import DetectionPipeline


def peak_rss_bytes():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [('size', wintypes.DWORD), ('page_faults', wintypes.DWORD),
                        ('peak_working_set', ctypes.c_size_t),
                        ('remaining_counters', ctypes.c_size_t * 7)]

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        read_memory = kernel32.K32GetProcessMemoryInfo
        read_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        read_memory.restype = wintypes.BOOL
        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        if not read_memory(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak_working_set
    import resource
    import sys
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def percentiles(samples):
    if not samples:
        return None
    return dict(zip(('p50', 'p95', 'p99', 'max'), np.percentile(samples, [50, 95, 99, 100]).tolist()))


def measure_live(pipeline, interface, duration):
    modes, verdicts = Counter(), Counter()
    end_to_end, scoring, unpaired = [], [], 0

    def emit(record):
        nonlocal unpaired
        result = pipeline.process_query(record)
        end_to_end.append((time() - record.timestamp) * 1000)
        scoring.append(result.processing_ms)
        unpaired += record.response_len == 0
        modes[result.inference_mode] += 1
        verdicts[result.label] += 1

    wall_start, cpu_start = perf_counter(), process_time()
    packets = capture_records(emit, interface=interface, duration=duration)
    wall = perf_counter() - wall_start
    cpu = process_time() - cpu_start
    return {
        'interface': interface,
        'requested_seconds': duration,
        'elapsed_seconds': wall,
        'port_53_packets': packets,
        'dns_queries_scored': len(scoring),
        'scored_queries_per_second': len(scoring) / wall,
        'unpaired_queries': unpaired,
        'scoring_ms': percentiles(scoring),
        'capture_timestamp_to_verdict_ms': percentiles(end_to_end),
        'process_cpu_seconds': cpu,
        'process_cpu_pct_of_one_core': 100 * cpu / wall,
        'process_lifetime_peak_rss_mib': peak_rss_bytes() / 1024**2,
        'inference_modes': dict(modes),
        'verdicts': dict(verdicts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', required=True)
    parser.add_argument('--seconds', type=int, default=300)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    try:
        report = json.dumps(measure_live(DetectionPipeline(), args.interface, args.seconds), indent=2)
        if args.output:
            with args.output.open('x', encoding='utf-8') as stream:
                stream.write(report + '\n')
        print(report)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
