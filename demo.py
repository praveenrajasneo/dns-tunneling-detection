"""
Full System Demo
Runs the complete detection pipeline against a curated set of realistic
DNS queries covering all major tunneling tools and benign traffic patterns.

Usage:
    python demo.py
    python demo.py --verbose
    python demo.py --export demo_results.csv
"""

import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(__file__))

# ── Known test vectors ─────────────────────────────────────────────────────
# Format: (domain, response_len, src_ip, expected_category, description)

TEST_VECTORS = [
    # ── Benign / whitelisted (CDN + major sites) ──────────────────────────
    ("www.google.com",                         200, "10.0.0.1",  "BENIGN",  "Google homepage"),
    ("mail.google.com",                        180, "10.0.0.1",  "BENIGN",  "Gmail"),
    ("a1234.akamaiedge.net",                   300, "10.0.0.2",  "BENIGN",  "Akamai CDN"),
    ("cdn.cloudflare.net",                     250, "10.0.0.3",  "BENIGN",  "Cloudflare CDN"),
    ("s3.amazonaws.com",                       200, "10.0.0.4",  "BENIGN",  "AWS S3"),
    ("api.github.com",                         180, "10.0.0.5",  "BENIGN",  "GitHub API"),
    ("static.fastly.net",                      220, "10.0.0.6",  "BENIGN",  "Fastly CDN"),
    ("youtube.com",                            190, "10.0.0.7",  "BENIGN",  "YouTube"),
    ("update.microsoft.com",                   210, "10.0.0.8",  "BENIGN",  "Windows Update"),
    ("www.wikipedia.org",                      170, "10.0.0.9",  "BENIGN",  "Wikipedia"),

    # ── Normal corporate traffic ───────────────────────────────────────────
    ("mail.company.internal",                   80, "192.168.1.10","LOW",   "Internal mail"),
    ("intranet.corp.local",                     60, "192.168.1.11","LOW",   "Intranet"),
    ("login.example.com",                      120, "192.168.1.12","LOW",   "Login portal"),
    ("api.payment.io",                         100, "192.168.1.13","LOW",   "Payment API"),
    ("blog.example.org",                        90, "192.168.1.14","LOW",   "Blog"),

    # ── iodine DNS tunneling (IP-over-DNS) ────────────────────────────────
    ("aabbccdd1122334455667788aabbcc.t.evil.com", 900, "10.1.2.3", "HIGH", "iodine hex payload"),
    ("AAJDFSKLAJSDHF3498SKJHAJHSDF23.tunnel.bad.net", 850, "10.1.2.4", "HIGH", "iodine base32"),
    ("ffeeddccbbaa998877665544332211.ns1.malware.cc", 780, "10.1.2.5", "HIGH", "iodine reverse hex"),

    # ── DNScat2 stealth mode (low-rate, shorter payloads) ─────────────────
    ("aHR0cHM6Ly9leGFtcGxlLmNvbQ.c2.attacker.net",  600, "10.2.0.1", "HIGH", "DNScat2 base64 C2"),
    ("dGhpcyBpcyBhIHRlc3Q.exfil.hacker.org",         550, "10.2.0.2", "HIGH", "DNScat2 b64 exfil"),
    ("SGVsbG8gV29ybGQ.tunnel.compromised.com",        500, "10.2.0.3", "HIGH", "DNScat2 short b64"),

    # ── dns2tcp (multi-label base64 labels) ───────────────────────────────
    ("d2hhdGV2ZXI.aXMgdGhpcw.dHVubmVs.evil.com",    700, "10.3.0.1", "HIGH", "dns2tcp multi-label"),
    ("cGF5bG9hZA.dGVzdA.ZXhmaWw.badguy.net",        650, "10.3.0.2", "HIGH", "dns2tcp base64 labels"),

    # ── Generic high-entropy random subdomains ────────────────────────────
    ("xq7zm2vp9rkn3jth8ydw4fca6bsle0iu5o1g.ns.evil.io", 400, "10.4.0.1", "HIGH", "Generic entropy"),
    ("3f8b2e1d7c9a4f6e0b5d2c8a1e7f3b9d5c2a4.exfil.ru", 450, "10.4.0.2", "HIGH", "Hex-like exfil"),
    ("aaabbbccc111222333444555666777888999.c2.net",      380, "10.4.0.3", "HIGH", "High digit ratio"),

    # ── Low-rate tunneling (DNScat2 stealth — 1-2 qpm) ───────────────────
    ("lRateTunnel1aGVsbG8.ns.evil.com",             300, "10.5.0.1", "MED", "Low-rate tunnel 1"),
    ("lRateTunnel2d29ybGQ.ns.evil.com",             310, "10.5.0.1", "MED", "Low-rate tunnel 2"),

    # ── Obfuscated entropy (adversarial) ──────────────────────────────────
    ("therearesomewordsinhere1234567890ab.evil.net", 350, "10.6.0.1", "MED", "Obfuscated-entropy"),
]


def _risk_category(label: str) -> str:
    if label == "BENIGN":      return "BENIGN"
    if label == "HIGH RISK":   return "HIGH"
    if label == "MEDIUM RISK": return "MED"
    return "LOW"


def run_demo(verbose: bool = False, export_path: str = None):
    from pipeline import DetectionPipeline, DNSRecord
    from classifiers import models_exist

    if not models_exist():
        print("ERROR: No trained models found. Run: python train.py")
        sys.exit(1)

    print("=" * 70)
    print("  DNS Tunneling Detector — Full System Demo")
    print("=" * 70)
    print(f"  Testing {len(TEST_VECTORS)} DNS queries\n")

    pipeline = DetectionPipeline(use_lstm=False)

    results     = []
    correct     = 0
    total_non_b = 0  # non-benign
    total_ms    = 0.0

    COLORS = {
        "HIGH RISK":   "\033[91m",
        "MEDIUM RISK": "\033[93m",
        "LOW RISK":    "\033[92m",
        "BENIGN":      "\033[94m",
    }
    RESET = "\033[0m"
    TICK  = "\033[92m✓\033[0m"
    CROSS = "\033[91m✗\033[0m"

    # Group output by category
    categories = ["BENIGN", "LOW", "MED", "HIGH"]
    vectors_by_cat = {c: [] for c in categories}
    for v in TEST_VECTORS:
        vectors_by_cat[v[3]].append(v)

    category_labels = {
        "BENIGN": "Whitelisted / Benign Traffic",
        "LOW":    "Normal Corporate Traffic",
        "MED":    "Medium-Risk / Low-Rate Tunneling",
        "HIGH":   "Active Tunneling (iodine, DNScat2, dns2tcp)",
    }

    for cat in categories:
        vectors = vectors_by_cat[cat]
        if not vectors:
            continue

        print(f"\n── {category_labels[cat]} {'─'*(48-len(category_labels[cat]))}")

        for domain, resp_len, src_ip, expected_cat, desc in vectors:
            record = DNSRecord(domain=domain, src_ip=src_ip,
                               response_len=resp_len)
            result = pipeline.process_query(record)

            actual_cat  = _risk_category(result.label)
            is_correct  = (expected_cat == actual_cat or
                           (expected_cat == "HIGH" and actual_cat == "MED") or
                           (expected_cat == "MED"  and actual_cat in ("HIGH","MED")))

            if expected_cat != "BENIGN":
                total_non_b += 1

            color = COLORS.get(result.label, "")
            mark  = TICK if is_correct else CROSS

            # Truncate domain for display
            d_display = (domain[:48] + "…") if len(domain) > 49 else domain
            print(f"  {mark} {color}{result.label:12}{RESET}  "
                  f"score={result.fused_score:.3f}  "
                  f"{d_display:<50}  ({desc})")

            if verbose and not result.whitelisted:
                print(f"       RF={result.p_rf:.3f}  rules={result.rule_score}/7  "
                      f"{', '.join(result.rule_reasons) or 'none'}")

            if is_correct:
                correct += 1
            total_ms += result.processing_ms
            results.append(result)

    total    = len(TEST_VECTORS)
    accuracy = correct / total * 100
    avg_ms   = total_ms / total
    high_det = sum(1 for r in results if r.label == "HIGH RISK")
    benign_c = sum(1 for r in results if r.label == "BENIGN")
    fp_cdn   = sum(1 for r, v in zip(results, TEST_VECTORS)
                   if v[3] == "BENIGN" and r.label != "BENIGN")

    print(f"\n{'═'*70}")
    print(f"  Demo Results")
    print(f"{'═'*70}")
    print(f"  Total queries        : {total}")
    print(f"  Correct              : {correct}  ({accuracy:.1f}%)")
    print(f"  HIGH RISK detected   : {high_det}")
    print(f"  Whitelisted (benign) : {benign_c}")
    print(f"  CDN False Positives  : {fp_cdn}")
    print(f"  Avg processing time  : {avg_ms:.2f} ms/query")
    print(f"  Total time           : {total_ms:.1f} ms")
    print(f"{'═'*70}")

    if fp_cdn == 0:
        print("  ✓ Zero CDN false positives")
    else:
        print(f"  ⚠ {fp_cdn} CDN domain(s) incorrectly flagged")

    # Export
    if export_path:
        df = pipeline.results_to_dataframe(results)
        df.to_csv(export_path, index=False)
        print(f"\n  Results exported to: {export_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DNS Tunneling Detector — Demo")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--export", type=str, default=None,
                        help="Export results to CSV")
    args = parser.parse_args()
    run_demo(verbose=args.verbose, export_path=args.export)
