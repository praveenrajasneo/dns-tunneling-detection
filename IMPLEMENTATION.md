# DNS Tunnel Observatory implementation

## Governing specification

The project follows **Capture-Held-Out Evaluation of Random Forest and LSTM
Models for DNS Tunneling Detection**. Its five-fold CSV benchmark runs through
`validate_real.py` and the packet-level prototype runs through `app.py`.
See [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md) for the benchmark and evidence mapping.

## Paper mapping

| Stage | Implementation |
| --- | --- |
| DNS parsing | Scapy offline replay and passive capture; UDP/TCP metadata; IPv4/IPv6 endpoints |
| CDN whitelist | Existing trusted-domain list; bundled tldextract public-suffix snapshot; bypass labeled BENIGN |
| Seven features | Query length, entropy, depth, n-gram deviation, digit ratio, temporal score, response/query ratio |
| Rule gate | Fewer than two matches bypass inference; two or more escalate |
| RF | Existing 150-tree balanced training implementation |
| LSTM | Existing two 64-unit layers, dropout .2, dense 32, batch normalization, 20-query input |
| Fusion | .6 RF + .4 LSTM once both are available; HIGH at .75; existing MEDIUM cutoff .35 |
| Event output | Rotating JSONL, 5 MB per file and three backups; records every risk branch |
| Dashboard | Ordered pages, feature/rule evidence, CSV/JSON exports; live event polling every 500 ms |

The paper does not specify a medium-risk lower boundary. The existing .35
implementation is retained and documented; HIGH uses the paper's .75 default.

## Corrected runtime behavior

- Replay uses capture timestamps for the 60-second temporal window. Domain-only
  inputs leave the temporal score at zero. CSV timing needs both source and time.
- Per-analysis temporal and LSTM state are isolated. The sequence observes every
  non-whitelisted query, including queries cleared by the rule gate.
- PCAP query/response pairing uses transport, endpoints, transaction ID and
  question. Sizes use the complete DNS message bytes. Responses have a five-second
  pairing timeout; unanswered queries retain response size zero.
- Where only a response length is supplied and query size is absent, the original
  FQDN-length denominator is retained as an approximation, identified in the UI.
- Prefiltered queries no longer display a rule proxy as an RF prediction.
  Missing models are labeled rules-only. Missing/disabled LSTM and LSTM warm-up
  are explicitly labeled RF-only; an RF probability is never displayed as an LSTM
  prediction. RF-only scores use RF probability until genuine fusion is possible.
- Live capture now sends every result to the event store through a callback.
  Dashboard refresh and packet scoring run independently.

## Evidence and limitations

Existing seven-feature fitted artifacts are preserved. They are not retrained or
rebranded as the 12-feature captured-data experiment. New distributions require
training and contain no fitted artifacts. The current legacy model metadata has
an unverified dataset filename; the dashboard presents it as recorded metadata.

Measured benchmark CSVs are the source for the research tables. The primary run
includes both RF baselines and the LSTM and fusion classifiers. The 20-row RF
uses 24 mean and standard deviation features drawn from the same windows as the
LSTM. Fusion uses the single-row RF probability. The synthetic feature-importance
figure comes from a separate experiment.

The 99.80% / 0.17% result covers archive-category classification on 12 numeric
features, not full seven-feature deployment, CDN FPR or independent live accuracy.
The runtime LSTM uses the legacy four-feature subset and sliding per-source
windows. The captured-data research runner uses separate 12-feature models and
non-overlapping capture-bounded windows. These input schemas remain distinct.
Generic training row order does not establish valid source sessions. Use the
capture-aware experiment runner for the paper's benchmark protocol. Operational
model training on validated raw-traffic sessions remains future work.

TCP DNS support depends on complete DNS messages being present in the capture;
this parser does not reconstruct fragmented TCP streams. Pairing adds up to five
seconds of observation delay for unanswered queries; per-query scoring time is a
different measurement. No four-hour live capture, low-rate validation or fresh
model training was performed for this interface and packaging change.

## Validation

- All 75 unit and integration tests passed after adding the paper's windowed RF.
- A full CPU rerun reproduced the decisions of the existing six benchmark
  methods. Reload checks covered both RF models, the LSTM and fusion across all
  6,000 endpoints. The five source archives reconstructed the same subset hash.
- Seven new regression tests cover capture pairing, timeout, observed timing,
  absent timing, inference status, sequence context, isolation and event storage.
- Dashboard pages and query/list/export flows are checked with Streamlit AppTest.
- Existing LSTM artifact successfully loaded on CPU; a 20-query smoke test
  reached genuine RF+LSTM fusion (both models produced probabilities).
- PowerShell installer, setup, launcher and publisher are syntax-checked.
- Distribution build records a per-file SHA-256 manifest and ZIP checksum.

Browser preview could not connect to the loopback development server in this
session, and Chrome automation was unavailable. Rendered appearance remains
unverified; functional interaction checks passed through Streamlit AppTest.

## Publishing

`build_release.py` prepares `dist/source` and a source ZIP without publishing.
`publish.ps1 -Repository owner/name -Public` builds and publishes a new public
repository with a concrete one-line installer. A working GitHub account is needed.
The public one-line installer is unavailable until that upload succeeds.
