"""Local dashboard for analyzing DNS traffic and reviewing detector output."""
from dataclasses import asdict
from pathlib import Path
import json
import tempfile

import pandas as pd
import streamlit as st

from classifiers import load_meta, lstm_exists, models_exist
from event_store import EventStore, recent_events
from features import FEATURE_NAMES
from live_monitor import LiveMonitor, capture_interfaces
from pipeline import DetectionPipeline, DNSRecord

ROOT = Path(__file__).resolve().parent
RISK_LABELS = {
    'HIGH RISK': 'High risk',
    'MEDIUM RISK': 'Needs review',
    'LOW RISK': 'Low risk',
    'BENIGN': 'Trusted domain',
}
INFERENCE = {
    'whitelist': ('Trusted domain list', 'This domain matched the trusted list and bypassed scoring.'),
    'rule-prefilter': ('Rule screening', 'Fewer than two rules fired, so the models were skipped.'),
    'rules-only': ('Rules only', 'The verdict comes from rule matches. No model was used.'),
    'RF-only': ('Random Forest', 'The verdict comes from the Random Forest.'),
    'RF-only (LSTM warming up)': ('Random Forest', 'The LSTM needs 20 observations from the same source.'),
    'RF+LSTM fusion': ('Random Forest + LSTM', 'The verdict combines 60% Random Forest and 40% LSTM.'),
}
FEATURE_LABELS = (
    'Query length', 'Shannon entropy', 'Label count', 'Bigram deviation',
    'Digit ratio', 'Timing score', 'Response-to-query size ratio',
)
PAGES = ['Overview', 'Analyze traffic', 'Findings', 'Live monitor', 'Setup', 'Research']

st.set_page_config(page_title='DNS Tunnel Observatory', page_icon=':material/dns:', layout='wide')
if 'page' not in st.session_state and st.query_params.get('view') == 'live':
    st.session_state['page'] = 'Live monitor'
st.markdown('''
<style>
.block-container {max-width: 1280px; padding-top: 2.8rem; padding-bottom: 4rem;}
h1 {letter-spacing: -.045em; line-height: 1.12;}
h2, h3 {letter-spacing: -.025em;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(110, 133, 147, .22);}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .36rem;}
[data-testid="stMetric"] {border-radius: .8rem;}
.brand {font-size: 1.1rem; font-weight: 700; letter-spacing: -.025em; line-height: 1.28;}
.hero {background: #123039; color: #f6fbf9; padding: clamp(1.65rem, 4vw, 3.2rem);
       border-radius: 1.05rem; margin-bottom: .65rem; border-left: .35rem solid #57c5aa;}
.hero h1 {color: inherit; font-size: clamp(2rem, 4.4vw, 3.45rem); margin: 0 0 .65rem; padding: 0;}
.hero p {color: #d8eae5; font-size: 1.06rem; max-width: 43rem; margin: 0;}
@media (max-width: 640px) { .block-container {padding-top: 1.4rem;} }
</style>
''', unsafe_allow_html=True)


def go_to(page):
    st.session_state['page'] = page


rf_available = models_exist()
lstm_available = lstm_exists()
with st.sidebar:
    st.markdown('<div class="brand">DNS Tunnel<br>Observatory</div>', unsafe_allow_html=True)
    st.caption('Local DNS analysis')
    st.divider()
    page = st.radio('Navigation', PAGES, label_visibility='collapsed', key='page')
    st.divider()
    with st.expander('Analysis settings'):
        threshold = st.slider('High-risk threshold', 0.50, 0.95, 0.75, 0.05,
                              help='Applies to model-based analysis. The default is 0.75.')
        use_lstm = st.toggle('Use LSTM when available', value=True)
    if not rf_available:
        st.caption('Random Forest training required')
    elif lstm_available and use_lstm:
        st.caption('Random Forest and LSTM files found')
    else:
        st.caption('Random Forest file found')


def new_pipeline():
    return DetectionPipeline(fusion_threshold=threshold, use_lstm=use_lstm)


@st.cache_resource
def local_monitor():
    return LiveMonitor()


def save_analysis(results, source):
    if results:
        store = EventStore()
        for result in results:
            store.write(result)
    st.session_state['analysis'] = {'events': [asdict(result) for result in results], 'source': source}


def verdict_name(event):
    return RISK_LABELS.get(event['label'], event['label'])


def inference_name(event):
    mode = event.get('inference_mode', 'unknown')
    return INFERENCE.get(mode, (mode, ''))[0]


def metrics(events):
    counts = pd.Series([event['label'] for event in events], dtype='object').value_counts()
    for col, (label, value) in zip(st.columns(4), [
        ('Queries', len(events)), ('High risk', counts.get('HIGH RISK', 0)),
        ('Needs review', counts.get('MEDIUM RISK', 0)), ('Trusted domain', counts.get('BENIGN', 0)),
    ]):
        col.metric(label, f'{value:,}', border=True)


def traffic_table(events, show_time=False):
    table = pd.DataFrame({
        'Domain': event['domain'],
        'Verdict': verdict_name(event),
        'Score': None if event.get('inference_mode') == 'whitelist' else event.get('fused_score'),
        'Decision method': inference_name(event),
        'Source IP': event.get('src_ip'),
        'Time': event.get('timestamp'),
    } for event in events)
    if show_time:
        table['Time'] = pd.to_datetime(table['Time'], unit='s', errors='coerce', utc=True)
    else:
        table = table.drop(columns='Time')
    st.dataframe(table, hide_index=True, width='stretch', column_config={
        'Domain': st.column_config.TextColumn(width='large'),
        'Score': st.column_config.NumberColumn(format='%.3f'),
        'Time': st.column_config.DatetimeColumn('Time (UTC)', format='MMM DD, HH:mm:ss'),
    })


def downloads(events, key):
    csv_col, json_col = st.columns(2)
    csv_col.download_button('Download CSV', pd.json_normalize(events).to_csv(index=False),
                            'dns-findings.csv', 'text/csv', key=f'{key}_csv', on_click='ignore')
    json_col.download_button('Download JSON', json.dumps(events, indent=2),
                             'dns-findings.json', 'application/json', key=f'{key}_json', on_click='ignore')


def decision_detail(events, key):
    with st.container(border=True):
        if len(events) > 1:
            index = st.selectbox('Query to inspect', range(len(events)), key=f'{key}_query',
                                 format_func=lambda i: f"{i + 1}. {events[i]['domain']} ({verdict_name(events[i])})")
            event = events[index]
        else:
            event = events[0]
        st.subheader(event['domain'])
        mode = event.get('inference_mode', 'unknown')
        explanation = INFERENCE.get(mode, (mode, ''))[1]
        notice = {'HIGH RISK': st.error, 'MEDIUM RISK': st.warning, 'BENIGN': st.success}.get(event['label'], st.info)
        notice(f"**{verdict_name(event)}**  \n{explanation}")
        if mode == 'whitelist':
            return
        cols = st.columns(2)
        cols[0].metric('Detection score', f"{event.get('fused_score', 0):.3f}")
        cols[1].metric('Rules triggered', f"{event.get('rule_score', 0)} / 7")
        for reason in event.get('rule_reasons', []):
            st.write(f'• {reason}')
        if event.get('features'):
            with st.expander('Features and model scores'):
                if mode.startswith('RF'):
                    st.write(f"Random Forest probability  **{event['p_rf']:.3f}**")
                if mode == 'RF+LSTM fusion':
                    st.write(f"LSTM probability  **{event['p_lstm']:.3f}**")
                labels = dict(zip(FEATURE_NAMES, FEATURE_LABELS))
                st.dataframe(pd.DataFrame([{'Feature': labels.get(name, name), 'Value': value}
                                           for name, value in event['features'].items()]),
                             hide_index=True, width='stretch')


analysis = st.session_state.get('analysis')
if page == 'Overview':
    st.markdown('''<div class="hero"><h1>DNS Tunnel Observatory</h1>
    <p>Check a domain, replay a packet capture, or review recent DNS activity.</p></div>''',
                unsafe_allow_html=True)
    primary, secondary = st.columns([1.6, 1], gap='large')
    with primary.container(border=True):
        st.subheader('Analyze DNS traffic')
        st.write('Start with a domain name, paste a list, or upload a CSV or packet capture. Files are processed locally.')
        st.button('Analyze traffic', type='primary', on_click=go_to, args=('Analyze traffic',))
    with secondary.container(border=True):
        st.subheader('Model readiness')
        if not rf_available:
            st.write('Rule-based analysis is available. Train the Random Forest to enable model scoring.')
        elif lstm_available and use_lstm:
            st.write('Random Forest and LSTM model files are present.')
        else:
            st.write('Random Forest is available. LSTM is turned off or its model file is missing.')
        st.button('Open setup', on_click=go_to, args=('Setup',))
    events = analysis['events'] if analysis else recent_events()
    st.subheader('Latest analysis' if analysis else 'Recent activity')
    if events:
        metrics(events)
        traffic_table(list(reversed(events[-8:])), show_time=True)
        st.button('Review findings', on_click=go_to, args=('Findings',))
    else:
        st.info('Analyzed queries will appear here and in Findings.')

elif page == 'Analyze traffic':
    st.title('Analyze traffic')
    if not rf_available:
        st.warning('Rule-based analysis is active. Train a Random Forest in Setup to enable model scoring.')
    mode = st.radio('Input source', ['Single query', 'Domain list', 'Upload file'], horizontal=True)
    run = False
    source = mode
    if mode == 'Single query':
        with st.form('single', border=True):
            domain = st.text_input('Domain name', placeholder='service.example.org')
            with st.expander('Optional DNS message details'):
                src = st.text_input('Source IP', placeholder='192.0.2.10')
                sizes = st.columns(2)
                query_size = sizes[0].number_input('Query size (bytes)', 0, 65535, 0)
                response = sizes[1].number_input('Response size (bytes)', 0, 65535, 0)
                st.caption('Use 0 when a size is unknown. With a response size only, the ratio approximates query size using the domain length.')
            run = st.form_submit_button('Analyze query', type='primary')
        record = DNSRecord(domain=domain.strip(), src_ip=src.strip() or '0.0.0.0',
                           response_len=int(response), query_len=int(query_size) or None)
    elif mode == 'Domain list':
        with st.container(border=True):
            domains = st.text_area('One domain per line', height=160, placeholder='www.example.org\napi.example.net')
            st.caption('Domain lists contain no timestamps or DNS message sizes.')
            names = [line.strip() for line in domains.splitlines() if line.strip()]
            run = st.button('Analyze list', type='primary', disabled=not names)
    else:
        with st.container(border=True):
            upload = st.file_uploader('Upload a query CSV or packet capture', type=['csv', 'pcap', 'pcapng'])
            with st.expander('CSV format and example'):
                st.write('Include a `domain` column. For timing, include `src_ip` and `timestamp` in Unix seconds, in time order for each source. Message sizes go in `response_len` and `query_len`.')
                st.download_button('Download CSV template',
                                   'domain,src_ip,timestamp,response_len,query_len\nwww.example.org,192.0.2.10,1797200000,100,33\n',
                                   'queries-template.csv', 'text/csv', on_click='ignore')
            run = st.button('Analyze file', type='primary', disabled=upload is None)
    if run:
        if mode == 'Single query' and not record.domain:
            st.error('Enter a domain name to analyze.')
        else:
            try:
                with st.spinner('Analyzing DNS queries…'):
                    detector = new_pipeline()
                    if mode == 'Single query':
                        results = [detector.process_query(record)]
                    elif mode == 'Domain list':
                        results = [detector.process_query(DNSRecord(domain=name)) for name in names]
                    else:
                        source = upload.name
                        with tempfile.TemporaryDirectory() as folder:
                            path = Path(folder) / ('input' + Path(upload.name).suffix.lower())
                            path.write_bytes(upload.getvalue())
                            results = (detector.process_csv(str(path)) if path.suffix == '.csv'
                                       else detector.process_pcap(str(path)))
                    save_analysis(results, source)
                    analysis = st.session_state['analysis']
            except Exception as exc:
                st.error(f'Analysis could not finish. {exc}')
    if analysis:
        st.divider()
        st.subheader('Latest analysis')
        st.caption(analysis['source'])
        events = analysis['events']
        if not events:
            st.info('No supported DNS queries were found in this analysis.')
        else:
            if len(events) > 1:
                metrics(events)
                traffic_table(events)
            decision_detail(events, 'analysis')
            downloads(events, 'analysis')

elif page == 'Findings':
    st.title('Findings')
    source = st.radio('Results to review', ['Latest analysis', 'Recent log'],
                      index=0 if analysis else 1, horizontal=True)
    events = (analysis['events'] if analysis else []) if source == 'Latest analysis' else recent_events()
    if not events:
        st.info('There are no queries in this view yet.')
        st.button('Analyze traffic', type='primary', on_click=go_to, args=('Analyze traffic',))
    else:
        metrics(events)
        filters = st.columns(2)
        search = filters[0].text_input('Search by domain or source IP').strip().casefold()
        labels = filters[1].multiselect('Verdict', list(RISK_LABELS), format_func=RISK_LABELS.get,
                                        placeholder='All verdicts')
        selected = [event for event in events if (not labels or event['label'] in labels)
                    and (search in event['domain'].casefold() or search in (event.get('src_ip') or '').casefold())]
        selected.sort(key=lambda event: event.get('fused_score', 0), reverse=True)
        st.caption(f'{len(selected):,} of {len(events):,} queries. Sorted by detection score.')
        if selected:
            traffic_table(selected, show_time=source == 'Recent log')
            with st.expander('Inspect a query'):
                decision_detail(selected, 'findings')
            downloads(selected, 'findings')
        else:
            st.info('No queries match these filters. Try a different search or clear the verdict filter.')

elif page == 'Live monitor':
    st.title('Live monitor')
    st.write('Monitor DNS queries from this PC on the selected network adapter.')
    monitor = local_monitor()
    with st.expander('Capture requirements'):
        st.write('Windows needs [Npcap](https://npcap.com/#download) and permission to capture on the adapter. '
                 'The monitor reads standard DNS on port 53. Encrypted DNS uses a different protocol.')
        st.caption('Monitoring continues while the local app is running. Use Stop monitoring before closing the dashboard.')

    state, _ = monitor.status()
    busy = state in ('Starting', 'Monitoring', 'Stopping')
    with st.container(border=True):
        try:
            adapters = capture_interfaces()
        except Exception:
            adapters = {}
        adapter = st.selectbox('Network adapter', [None, *adapters], disabled=busy,
                               format_func=lambda item: adapters[item] if item else 'System default')
        start, stop = st.columns(2)
        if start.button('Start monitoring', type='primary', disabled=busy):
            monitor.start(adapter, threshold, use_lstm)
            st.rerun()
        if stop.button('Stop monitoring', disabled=not busy or state == 'Stopping'):
            monitor.stop()
            st.rerun()

    @st.fragment(run_every=1 if busy else None)
    def live_view():
        current, error = monitor.status()
        if busy and current in ('Stopped', 'Capture unavailable'):
            st.rerun(scope='app')
        if error:
            st.error(f'{current}. {error}')
            st.caption('Check that Npcap is installed and that this app has capture permission, or choose a different adapter.')
        elif current == 'Monitoring':
            st.success('Monitoring local DNS traffic')
        else:
            st.info(current)
        events = recent_events(limit=50, origin='live')
        if events:
            st.caption(f'Showing the latest {len(events)} captured DNS queries.')
            metrics(events)
            traffic_table(list(reversed(events)), show_time=True)
        elif current == 'Monitoring':
            st.caption('Waiting for DNS queries on this adapter.')
    live_view()

elif page == 'Setup':
    st.title('Set up the detector')
    st.write('Run these commands from the project directory in PowerShell.')
    cols = st.columns(2)
    cols[0].metric('Random Forest file', 'Found' if rf_available else 'Train model', border=True)
    cols[1].metric('LSTM file', 'Found' if lstm_available else 'Train model', border=True)
    with st.expander('Install dependencies'):
        st.code('.\\setup.ps1', language='powershell')
        st.caption('Requires Python 3.10–3.12. Setup creates a virtual environment and opens the dashboard.')
    st.subheader('Train the models')
    real, demo = st.tabs(['Use labeled data', 'Try a synthetic demo'])
    with real:
        st.code('.\\.venv\\Scripts\\python.exe train.py --dataset data\\training.csv', language='powershell')
        st.write('Use a CSV containing the seven feature columns and a binary `label`. Timing and response features require observed timestamps and paired DNS messages.')
        with st.expander('Required column names'):
            st.code(','.join([*FEATURE_NAMES, 'label']))
    with demo:
        st.code('.\\.venv\\Scripts\\python.exe train.py', language='powershell')
        st.caption('This trains on generated examples for demonstration. Real-traffic performance requires labeled traffic.')
    with st.expander('Random Forest only'):
        st.code('.\\setup.ps1 -RFOnly -NoLaunch\n'
                '.\\.venv\\Scripts\\python.exe train.py --skip-lstm\n'
                '.\\launch.ps1', language='powershell')
    with st.expander('Launch and check models'):
        st.code('.\\launch.ps1\n.\\launch.ps1 -Check', language='powershell')
        meta = load_meta()
        if meta:
            st.json(meta)
        else:
            st.caption('No training metadata is installed.')
    st.button('Go to analysis', type='primary', on_click=go_to, args=('Analyze traffic',))

else:
    st.title('Research')
    st.write('The paper benchmark compares classifiers on 12 numeric CSV attributes. The local detector uses seven packet features.')
    experiments = {
        'Capture-held-out benchmark': 'real_validation/pooled_results.csv',
        'Synthetic demonstration': 'paper_experiment/measured_results.csv',
        'Exploratory calibration': 'calibrated_validation/pooled_results.csv',
    }
    experiment = st.radio('Experiment', list(experiments), horizontal=True)
    path = ROOT / 'output' / experiments[experiment]
    if path.is_file():
        data = pd.read_csv(path)
        if experiment == 'Capture-held-out benchmark':
            fusion = data[data.method.eq('RF+LSTM fusion')]
            if not fusion.empty:
                row = fusion.iloc[0]
                cols = st.columns(3)
                cols[0].metric('Fusion accuracy', f'{row.accuracy_pct:.2f}%', border=True)
                cols[1].metric('Benign false-positive rate', f'{row.fpr_pct:.2f}%', border=True)
                cols[2].metric('Held-out windows', f'{int(row.n):,}', border=True)
                st.caption('Labels come from capture archive categories. Repeated feature patterns limit conclusions about deployment.')
        st.dataframe(data, hide_index=True, width='stretch')
        st.download_button('Download measurements', data.to_csv(index=False), path.name, 'text/csv', on_click='ignore')
    else:
        st.info('No measurements are included for this experiment.')
    with st.expander('Reproduce the measurements'):
        st.code('python validate_real.py --archives-dir PATH_TO_ARCHIVES\npython report_validation.py\n'
                'python validate_pcap.py --pcap capture.pcap\n'
                'python paper_experiment.py --synthetic\npython report_synthetic.py', language='powershell')
